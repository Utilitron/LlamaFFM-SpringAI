package ffm.llama.spring;

import ffm.llama.chat.ChatRequest;
import ffm.llama.chat.ChatTool;
import ffm.llama.chat.Message;
import ffm.llama.chat.ToolCall;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationResult;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.tool.ToolCallback;

import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.BiConsumer;
import java.util.function.BooleanSupplier;
import java.util.stream.Stream;

/**
 * Chats through the template in the model file, which can turn thinking on and off. LlamaFFM then reads the model's
 * thoughts, answer and tool calls apart.
 */
class TemplateChat {

    /** Key of the model's thoughts in the metadata of an assistant message, as in Spring AI's own models */
    static final String REASONING = "reasoningContent";

    private final LlmService llmService;
    private final String model;
    private final LlamaSampler.SamplerConfig samplerConfig;
    private final LlamaFFMChatOptions options;
    private final List<ChatTool> tools;

    /**
     * @param message The answer, with the thoughts in its metadata
     * @param cutOff  Whether the answer reached the token limit or filled the context
     */
    record Reply(AssistantMessage message, boolean cutOff, GenerationResult result) {}

    TemplateChat(
            LlmService llmService,
            String model,
            LlamaSampler.SamplerConfig samplerConfig,
            LlamaFFMChatOptions options,
            Collection<ToolCallback> tools) {
        this.llmService = llmService;
        this.model = model;
        this.samplerConfig = samplerConfig;
        this.options = options;
        this.tools = tools.stream()
                .map(ToolCallback::getToolDefinition)
                .map(tool -> new ChatTool(tool.name(), tool.description(), tool.inputSchema()))
                .toList();
    }

    /**
     * @param output Takes new answer text and new thoughts, one of which can be empty
     */
    Reply answer(List<org.springframework.ai.chat.messages.Message> messages, BooleanSupplier cancelled, BiConsumer<String, String> output) {
        ChatRequest request = ChatRequest.builder()
                .messages(messages.stream().flatMap(TemplateChat::translate).toList())
                .tools(tools)
                .enableThinking(options.getThinking())
                .build();

        StopSequenceFilter filter = new StopSequenceFilter(options.getStopSequences());
        StringBuilder written = new StringBuilder();
        // LlmService takes 0 for no limit
        int maxTokens = options.getMaxTokens() != null ? Math.max(1, options.getMaxTokens()) : 0;

        LlmService.ChatResult result = llmService.chat(model, request, samplerConfig, maxTokens, delta -> {
            if (cancelled.getAsBoolean()) return false;
            String text = filter.accept(delta.content());
            written.append(text);
            if (!text.isEmpty() || !delta.reasoning().isEmpty()) output.accept(text, delta.reasoning());
            return !filter.isStopped();
        });
        String rest = filter.finish();
        written.append(rest);
        if (!rest.isEmpty()) output.accept(rest, "");

        Message message = result.message();
        boolean cutOff = !filter.isStopped() && switch (result.generation().finishReason()) {
            case MAX_TOKENS, CONTEXT_FULL -> true;
            case END_OF_GENERATION, CALLBACK -> false;
        };
        AssistantMessage answer = AssistantMessage.builder()
                .content(filter.isStopped() ? written.toString() : message.content())
                .properties(reasoning(message.reasoningContent()))
                // A call that was cut off can have broken arguments
                .toolCalls(cutOff || filter.isStopped() ? List.of() : message.toolCalls().stream()
                        .map(call -> new AssistantMessage.ToolCall(call.id() == null || call.id().isEmpty() ? UUID.randomUUID().toString() : call.id(),
                                "function", call.name(), call.arguments()))
                        .toList())
                .build();
        return new Reply(answer, cutOff, result.generation());
    }

    static Map<String, Object> reasoning(String text) {
        return text.isEmpty() ? Map.of() : Map.of(REASONING, text);
    }

    private static Stream<Message> translate(org.springframework.ai.chat.messages.Message message) {
        if (message instanceof ToolResponseMessage tool) {
            return tool.getResponses().stream().map(response -> Message.tool(response.id(), response.name(), response.responseData()));
        }
        String text = message.getText() != null ? message.getText() : "";
        if (message instanceof AssistantMessage assistant) {
            List<ToolCall> calls = assistant.getToolCalls().stream()
                    .map(call -> new ToolCall(call.id(), call.name(), call.arguments())).toList();
            // The template decides whether the model sees its earlier thoughts
            Object reasoning = assistant.getMetadata().get(REASONING);
            return Stream.of(new Message("assistant", text, null, reasoning != null ? reasoning.toString() : null, calls, null, null));
        }
        return Stream.of(new Message(message.getMessageType().getValue(), text, null, null, null, null, null));
    }
}
