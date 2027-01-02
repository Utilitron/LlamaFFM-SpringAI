package ffm.llama.spring.toolcalls;

import ffm.llama.service.LlmService;
import ffm.llama.message.*;
import ffm.llama.spring.MessageTranslator;
import ffm.llama.spring.utils.ModelHandle;
import ffm.llama.spring.toolcalls.parsers.*;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.metadata.ChatGenerationMetadata;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.support.UsageCalculator;
import org.springframework.ai.tool.ToolCallback;

import java.util.*;
import java.util.function.Function;

import static ffm.llama.spring.utils.JsonUtil.formatToolsAsJson;

/**
 * Comprehensive tool calling support for llama.cpp models in Spring AI.
 * Backed by FFM and native chat templates.
 */
public class ToolCallingEngine {

    private static final int MAX_ITERATIONS = 10;

    private final Map<String, ToolCallback> toolCallbacks;
    private final String templateName;
    private final ToolCallParser parser;

    /**
     * Create a tool calling engine.
     *
     * @param llmService    The underlying llama.cpp service
     * @param modelHandle   Type-safe model identifier
     * @param toolCallbacks Map of available tool callbacks
     */
    public ToolCallingEngine(LlmService llmService, ModelHandle modelHandle, Map<String, ToolCallback> toolCallbacks) {
        this.toolCallbacks = toolCallbacks;

        // Get template name from model info
        this.templateName = llmService.getModelInfo(modelHandle.getFileName()).templateName();

        // Get parser for template
        this.parser = getParserForTemplate(templateName);
    }

    /**
     * Get the template strategy for this model
     */
    private ToolCallParser getParserForTemplate(String templateName) {
        return switch (templateName.toLowerCase()) {
            case "llama3" -> new Llama3Parser(toolCallbacks.keySet());
            case "mistral-v3", "mistral-v7", "mistral-v3-tekken", "mistral-v7-tekken" -> new MistralParser();
            case "chatml", "phi3", "phi4" -> new ChatMLParser(toolCallbacks.keySet());
            case "command-r" -> new CommandRParser();
            case "deepseek2", "deepseek3" -> new DeepSeekParser(toolCallbacks.keySet());
            default -> new GenericParser(toolCallbacks.keySet());
        };
    }

    /**
     * Describe the tools to the model, run the tools it calls, and let it answer with their results.
     * With internal tool execution turned off, return its calls instead.
     *
     * @param messages  Initial conversation messages
     * @param generator Generates the reply to a conversation, applying the sampling, token and stop settings
     * @param options   Chat options, with the context for the tools
     * @return The model's last reply, with the token usage of all its replies
     */
    public ChatResponse generate(
            List<LlmMessage> messages,
            Function<List<LlmMessage>, ChatResponse> generator,
            ToolCallingChatOptions options) {

        // Wrap the first system message with the Tools interface to trigger native injection
        List<LlmMessage> conversationHistory = new ArrayList<>(messages);
        injectToolsInterface(conversationHistory, formatToolsAsJson(toolCallbacks));

        boolean runTools = ToolCallingChatOptions.isInternalToolExecutionEnabled(options);
        ChatResponse previous = null;

        // Agentic loop
        for (int iteration = 0; iteration < MAX_ITERATIONS; iteration++) {
            // Generate response
            ChatResponse response = withUsageOf(previous, generator.apply(conversationHistory));
            String text = response.getResult().getOutput().getText();

            // Parse tool calls
            List<ToolCall> toolCalls = parser.parseToolCalls(withoutThinking(text));

            if (toolCalls.isEmpty()) return response;
            if (!runTools) return withToolCalls(response, toolCalls);

            // Add assistant message with tool call intent
            conversationHistory.add(new ChatMessage(MessageRole.ASSISTANT, text));

            // Execute tool calls with context
            List<ToolResponseMessage.ToolResponse> toolResponses = executeTools(toolCalls, new ToolContext(options.getToolContext()));

            // Add tool results back to history
            Message springToolMsg = ToolResponseMessage.builder().responses(toolResponses).build();

            conversationHistory.addAll(MessageTranslator.translate(List.of(springToolMsg)));
            previous = response;
        }

        // Max iterations reached
        throw new IllegalStateException("Tool calling exceeded maximum iterations (" + MAX_ITERATIONS + ")");
    }

    /**
     * Run the tools that the model calls, and let it answer with their results, for replies that already have their
     * calls apart. With internal tool execution turned off, return the calls instead.
     *
     * @param messages  Initial conversation messages
     * @param generator Generates the reply to a conversation
     * @param options   Chat options, with the context for the tools
     * @return The model's last reply, with the token usage of all its replies
     */
    public ChatResponse runCalls(List<Message> messages, Function<List<Message>, ChatResponse> generator, ToolCallingChatOptions options) {
        List<Message> conversation = new ArrayList<>(messages);
        boolean runTools = ToolCallingChatOptions.isInternalToolExecutionEnabled(options);
        ChatResponse previous = null;

        for (int iteration = 0; iteration < MAX_ITERATIONS; iteration++) {
            ChatResponse response = withUsageOf(previous, generator.apply(conversation));
            AssistantMessage reply = response.getResult().getOutput();
            if (!reply.hasToolCalls()) return response;
            if (!runTools) {
                ChatGenerationMetadata metadata = ChatGenerationMetadata.builder().finishReason("TOOL_CALLS").build();
                return new ChatResponse(List.of(new Generation(reply, metadata)), response.getMetadata());
            }

            ToolContext toolContext = new ToolContext(options.getToolContext());
            conversation.add(reply);
            conversation.add(ToolResponseMessage.builder().responses(reply.getToolCalls().stream()
                    .map(call -> new ToolResponseMessage.ToolResponse(call.id(), call.name(), runTool(call.name(), call.arguments(), toolContext)))
                    .toList()).build());
            previous = response;
        }
        throw new IllegalStateException("Tool calling exceeded maximum iterations (" + MAX_ITERATIONS + ")");
    }

    /**
     * Add the token usage of the previous reply
     */
    private static ChatResponse withUsageOf(ChatResponse previous, ChatResponse response) {
        ChatResponseMetadata metadata = ChatResponseMetadata.builder()
                .model(response.getMetadata().getModel())
                .usage(UsageCalculator.getCumulativeUsage(response.getMetadata().getUsage(), previous))
                .build();
        return new ChatResponse(response.getResults(), metadata);
    }

    /**
     * Add the tool calls for the application to run.
     * The text keeps the raw output, so the model sees its own call when the history comes back.
     */
    private static ChatResponse withToolCalls(ChatResponse response, List<ToolCall> toolCalls) {
        AssistantMessage message = AssistantMessage.builder()
                .content(response.getResult().getOutput().getText())
                .toolCalls(toolCalls.stream()
                        .map(call -> new AssistantMessage.ToolCall(UUID.randomUUID().toString(), "function", call.name(), call.arguments()))
                        .toList())
                .build();
        ChatGenerationMetadata metadata = ChatGenerationMetadata.builder().finishReason("TOOL_CALLS").build();
        return new ChatResponse(List.of(new Generation(message, metadata)), response.getMetadata());
    }

    /**
     * Leave out what a reasoning model wrote while thinking. It may mention a call there without making it.
     * The opening tag can be missing, because some templates put it in the prompt.
     */
    static String withoutThinking(String output) {
        int end = output.lastIndexOf("</think>");
        String text = end == -1 ? output : output.substring(end + "</think>".length());
        int unfinished = text.indexOf("<think>");
        return unfinished == -1 ? text : text.substring(0, unfinished);
    }

    /**
     * Injects the Tools interface into the conversation history
     */
    private void injectToolsInterface(List<LlmMessage> history, String toolsJson) {
        for (int i = 0; i < history.size(); i++) {
            LlmMessage m = history.get(i);
            if (m.role() == MessageRole.SYSTEM) {
                history.set(i, new ChatMessageWithTools(m.role(), m.content(), toolsJson));
                return;
            }
        }
        // Fallback: prepend a system message if none exists
        history.addFirst(new ChatMessageWithTools(MessageRole.SYSTEM, "You are a helpful assistant with tools.", toolsJson));
    }

    /**
     * Execute tool calls and collect responses
     */
    private List<ToolResponseMessage.ToolResponse> executeTools(List<ToolCall> toolCalls, ToolContext toolContext) {
        List<ToolResponseMessage.ToolResponse> responses = new ArrayList<>();

        for (ToolCall call : toolCalls) {
            String result = runTool(call.name(), call.arguments(), toolContext);
            responses.add(new ToolResponseMessage.ToolResponse(UUID.randomUUID().toString(), call.name(), result));
        }

        return responses;
    }

    private String runTool(String name, String arguments, ToolContext toolContext) {
        ToolCallback callback = toolCallbacks.get(name);
        if (callback == null) return "Error: Unknown function: " + name;
        try {
            return callback.call(arguments, toolContext);
        } catch (Exception e) {
            return "Error executing " + name + ": " + e.getMessage();
        }
    }

    /**
     * Command-R template strategy (Cohere)
     * Uses special action syntax
     * /
     static class CommandR cleaner implements ToolCallParser {

     public String cleanResponse(String response) {
     // Remove all special Command-R tags
     String cleaned = response.replaceAll("<\\|START_THINKING\\|>.*?<\\|END_THINKING\\|>", "");
     cleaned = cleaned.replaceAll("<\\|START_ACTION\\|>.*?<\\|END_ACTION\\|>", "");
     cleaned = cleaned.replaceAll("<\\|START_RESPONSE\\|>|</?\\|START_RESPONSE\\|>", "");
     cleaned = cleaned.replaceAll("<\\|END_RESPONSE\\|>", "");
     cleaned = cleaned.replaceAll("<\\|END_OF_TURN_TOKEN\\|>", "");
     cleaned = cleaned.replaceAll("<\\|START_OF_TURN_TOKEN\\|><\\|CHATBOT_TOKEN\\|>", "");
     return cleaned.trim();
     }    }
     */
}