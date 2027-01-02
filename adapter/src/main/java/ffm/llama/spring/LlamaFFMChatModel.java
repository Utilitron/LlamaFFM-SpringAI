package ffm.llama.spring;

import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationResult;
import ffm.llama.message.LlmMessage;

import ffm.llama.spring.toolcalls.ToolCallingEngine;
import ffm.llama.spring.utils.ModelHandle;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.metadata.ChatGenerationMetadata;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.StreamingChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.tool.ToolCallback;
import reactor.core.publisher.Flux;
import reactor.core.publisher.FluxSink;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Spring AI ChatModel and StreamingChatModel implementations backed by llama.cpp via FFM bindings.
 *
 * Supports:
 * - Standard chat completion
 * - Streaming responses
 * - Tool/function calling: returns the model's tool calls, which ChatClient executes
 * - Stop sequences
 * - Finish reasons and token usage
 * - Thinking on or off, with the thoughts apart from the answer
 * - Temperature, top-p, top-k, min-p sampling
 */
public class LlamaFFMChatModel implements ChatModel, StreamingChatModel {

    // Command-R wraps its answers in these control tokens
    private static final Set<String> RESPONSE_MARKERS = Set.of("<|START_RESPONSE|>", "<|END_RESPONSE|>");

    private final LlmService llmService;
    private final ModelHandle modelHandle;
    private final LlamaFFMChatOptions defaultOptions;

    /**
     * Create a chat model with defaults
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Path to the loaded model
     */
    public LlamaFFMChatModel(LlmService llmService, String modelPath) {
        this(llmService, modelPath, LlamaFFMChatOptions.builder().build());
    }

    /**
     * Create a chat model with custom defaults
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Path to the loaded model
     * @param defaultOptions Default chat options
     */
    public LlamaFFMChatModel(LlmService llmService, String modelPath, LlamaFFMChatOptions defaultOptions) {
        this.llmService = llmService;
        this.modelHandle = ModelHandle.fromPath(modelPath);
        this.defaultOptions = defaultOptions;
    }

    @Override
    public LlamaFFMChatOptions getOptions() {
        return this.defaultOptions;
    }

    /**
     * Get the model identifier for this chat model.
     *
     * @return ModelHandle containing normalized model filename
     */
    public ModelHandle getModelHandle() {
        return modelHandle;
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        // Merge options: prompt options override defaults
        LlamaFFMChatOptions options = mergeOptions(prompt.getOptions());

        // Translate Spring AI messages to LlmService format
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map ChatOptions to SamplerConfig
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        if (options.getThinking() != null) {
            return toResponse(templateChat(samplerConfig, options).answer(prompt.getInstructions(), () -> false, (text, reasoning) -> {}));
        }

        // With tools, describe them to the model and return any calls it makes
        if (hasTools(options)) {
            ToolCallingEngine toolEngine = new ToolCallingEngine(llmService, modelHandle, callbacksByName(options));
            StringBuilder output = new StringBuilder();
            Completion completion = generateText(toolEngine.withToolDefinitions(messages), samplerConfig, options, () -> false, output::append);
            return toResponse(toolEngine.toAssistantMessage(output.toString()), completion);
        }

        // Standard generation without tools
        StringBuilder content = new StringBuilder();
        Completion completion = generateText(messages, samplerConfig, options, () -> false, content::append);
        return toResponse(new AssistantMessage(content.toString()), completion);
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        // Merge options
        LlamaFFMChatOptions options = mergeOptions(prompt.getOptions());

        // Translate messages
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map to sampler config
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        return Flux.create(sink -> {
            try {
                if (options.getThinking() != null) {
                    streamWithThoughts(sink, prompt, samplerConfig, options);
                } else if (hasTools(options)) {
                    streamWithTools(sink, messages, samplerConfig, options);
                } else {
                    Completion completion = generateText(messages, samplerConfig, options, sink::isCancelled, text -> emit(sink, text));

                    // The reason and the usage are only known at the end, so they follow the text
                    sink.next(toResponse(new AssistantMessage(""), completion));
                }

                sink.complete();

            } catch (Exception e) {
                sink.error(e);
            }
        });
    }

    private TemplateChat templateChat(LlamaSampler.SamplerConfig samplerConfig, LlamaFFMChatOptions options) {
        return new TemplateChat(llmService, modelHandle.getFileName(), samplerConfig, options,
                hasTools(options) ? options.getToolCallbacks() : List.of());
    }

    /**
     * Stream the thoughts and the answer as they are written. The last response has all the thoughts, for the
     * history, and the tool calls.
     */
    private void streamWithThoughts(FluxSink<ChatResponse> sink, Prompt prompt, LlamaSampler.SamplerConfig samplerConfig, LlamaFFMChatOptions options) {
        TemplateChat.Reply reply = templateChat(samplerConfig, options).answer(prompt.getInstructions(), sink::isCancelled, (text, reasoning) ->
                sink.next(new ChatResponse(List.of(new Generation(AssistantMessage.builder()
                        .content(text).properties(TemplateChat.reasoning(reasoning)).build())))));
        AssistantMessage last = AssistantMessage.builder()
                .content("")
                .properties(TemplateChat.reasoning(reply.message().getMetadata().getOrDefault(TemplateChat.REASONING, "").toString()))
                .toolCalls(reply.message().getToolCalls())
                .build();
        sink.next(toResponse(last, completion(reply)));
    }

    private ChatResponse toResponse(TemplateChat.Reply reply) {
        return toResponse(reply.message(), completion(reply));
    }

    private static Completion completion(TemplateChat.Reply reply) {
        return new Completion(reply.cutOff() ? "LENGTH" : "STOP",
                new DefaultUsage(reply.result().promptTokens(), reply.result().generatedTokens()));
    }

    /**
     * Stream the reply while the model may call tools. Text that could be a tool call waits until the model is
     * done, and comes last, together with the calls that it makes.
     */
    private void streamWithTools(
            FluxSink<ChatResponse> sink,
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            LlamaFFMChatOptions options) {

        ToolCallingEngine toolEngine = new ToolCallingEngine(llmService, modelHandle, callbacksByName(options));
        ToolCallTextFilter filter = new ToolCallTextFilter();
        StringBuilder output = new StringBuilder();

        Completion completion = generateText(toolEngine.withToolDefinitions(messages), samplerConfig, options, sink::isCancelled, text -> {
            output.append(text);
            emit(sink, filter.accept(text));
        });

        // The calls are read from the whole reply, because the text before one can show that it is only an example
        AssistantMessage rest = AssistantMessage.builder()
                .content(filter.held())
                .toolCalls(toolEngine.toAssistantMessage(output.toString()).getToolCalls())
                .build();
        sink.next(toResponse(rest, completion));
    }

    /**
     * Send text to the stream, unless it is empty because a character or a possible stop sequence is incomplete
     */
    private static void emit(FluxSink<ChatResponse> sink, String text) {
        if (!text.isEmpty()) {
            sink.next(new ChatResponse(List.of(new Generation(new AssistantMessage(text)))));
        }
    }

    private static boolean hasTools(LlamaFFMChatOptions options) {
        return options.getToolCallbacks() != null && !options.getToolCallbacks().isEmpty();
    }

    private static Map<String, ToolCallback> callbacksByName(LlamaFFMChatOptions options) {
        Map<String, ToolCallback> callbacks = new LinkedHashMap<>();
        for (ToolCallback callback : options.getToolCallbacks()) {
            callbacks.put(callback.getToolDefinition().name(), callback);
        }
        return callbacks;
    }

    /**
     * Generate text up to the first stop sequence, the token limit, or cancellation
     */
    private Completion generateText(
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            ChatOptions options,
            BooleanSupplier cancelled,
            Consumer<String> output) {

        StopSequenceFilter filter = new StopSequenceFilter(options.getStopSequences());
        // LlmService takes 0 for no limit
        int maxTokens = options.getMaxTokens() != null ? Math.max(1, options.getMaxTokens()) : 0;

        GenerationResult result = llmService.generateStreaming(modelHandle.getFileName(), messages, samplerConfig, maxTokens, token -> {
            if (cancelled.getAsBoolean()) return false;
            output.accept(filter.accept(RESPONSE_MARKERS.contains(token) ? "" : token));
            return !filter.isStopped();
        });
        output.accept(filter.finish());

        // A stop sequence can also complete with the last token that the limit allows
        boolean cutOff = !filter.isStopped() && switch (result.finishReason()) {
            case MAX_TOKENS, CONTEXT_FULL -> true;
            case END_OF_GENERATION, CALLBACK -> false;
        };
        return new Completion(cutOff ? "LENGTH" : "STOP", new DefaultUsage(result.promptTokens(), result.generatedTokens()));
    }

    /**
     * Wrap a reply in Spring AI's response, with its finish reason and token usage
     */
    private ChatResponse toResponse(AssistantMessage message, Completion completion) {
        ChatGenerationMetadata generationMetadata = ChatGenerationMetadata.builder()
                .finishReason(message.hasToolCalls() ? "TOOL_CALLS" : completion.finishReason())
                .build();
        ChatResponseMetadata metadata = ChatResponseMetadata.builder()
                .model(modelHandle.getFileName())
                .usage(completion.usage())
                .build();
        return new ChatResponse(List.of(new Generation(message, generationMetadata)), metadata);
    }

    /**
     * Merge prompt options with defaults
     */
    private LlamaFFMChatOptions mergeOptions(ChatOptions promptOptions) {
        if (promptOptions == null) {
            return defaultOptions;
        }

        // Prompt options override the defaults, which fill in whatever the prompt leaves unset
        return LlamaFFMChatOptions.fromGeneric(promptOptions, defaultOptions);
    }

    /**
     * How a reply ended, and its token counts
     */
    private record Completion(String finishReason, Usage usage) {}
}
