package ffm.llama.spring;

import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.message.LlmMessage;

import ffm.llama.spring.toolcalls.ToolCallingEngine;
import ffm.llama.spring.utils.ModelHandle;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.StreamingChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import reactor.core.publisher.Flux;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Spring AI ChatModel and StreamingChatModel implementations backed by llama.cpp via FFM bindings.
 *
 * Supports:
 * - Standard chat completion
 * - Streaming responses
 * - Tool/function calling (Llama 3.1+ format)
 * - Stop sequences
 * - Temperature, top-p, top-k, min-p sampling
 */
public class LlamaFFMChatModel implements ChatModel, StreamingChatModel {

    // Command-R wraps its answers in these control tokens
    private static final Set<String> RESPONSE_MARKERS = Set.of("<|START_RESPONSE|>", "<|END_RESPONSE|>");

    private final LlmService llmService;
    private final ModelHandle modelHandle;
    private final LlamaFFMChatOptions defaultOptions;
    private final Map<String, ToolCallback> toolCallbacks;

    /**
     * Create a chat model with defaults
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Path to the loaded model
     */
    public LlamaFFMChatModel(LlmService llmService, String modelPath) {
        this(llmService, modelPath, LlamaFFMChatOptions.builder().build(), new HashMap<>());
    }

    /**
     * Create a chat model with custom defaults
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Path to the loaded model
     * @param defaultOptions Default chat options
     */
    public LlamaFFMChatModel(LlmService llmService, String modelPath, LlamaFFMChatOptions defaultOptions) {
        this(llmService, modelPath, defaultOptions, new HashMap<>());
    }

    /**
     * Create a chat model with tool callbacks
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Path to the loaded model
     * @param defaultOptions Default chat options
     * @param toolCallbacks Registered tool callbacks for tool calling
     */
    public LlamaFFMChatModel(LlmService llmService, String modelPath, LlamaFFMChatOptions defaultOptions, Map<String, ToolCallback> toolCallbacks) {
        this.llmService = llmService;
        this.modelHandle = ModelHandle.fromPath(modelPath);
        this.defaultOptions = defaultOptions;
        this.toolCallbacks = toolCallbacks != null ? toolCallbacks : new HashMap<>();
    }

    @Override
    public LlamaFFMChatOptions getDefaultOptions() {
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
        ChatOptions options = mergeOptions(prompt.getOptions());

        // Translate Spring AI messages to LlmService format
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map ChatOptions to SamplerConfig
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        GenerationConfig genConfig = new GenerationConfig(options);

        // Check if tool calling is requested
        if (options instanceof ToolCallingChatOptions toolOptions) {
            Set<String> toolNames = toolOptions.getToolNames();
            List<ToolCallback> promptToolCallbacks = toolOptions.getToolCallbacks();

            // Merge tool callbacks: default callbacks + prompt callbacks
            Map<String, ToolCallback> mergedCallbacks = new HashMap<>(this.toolCallbacks);
            if (promptToolCallbacks != null) {
                for (ToolCallback callback : promptToolCallbacks) {
                    mergedCallbacks.put(callback.getToolDefinition().name(), callback);
                }
            }

            // Filter to only enabled tools
            Map<String, ToolCallback> enabledCallbacks = new HashMap<>();
            if (toolNames != null && !toolNames.isEmpty()) {
                for (String toolName : toolNames) {
                    ToolCallback callback = mergedCallbacks.get(toolName);
                    if (callback != null) {
                        enabledCallbacks.put(toolName, callback);
                    }
                }
            } else if (!mergedCallbacks.isEmpty()) {
                // No specific tools requested - enable all available
                enabledCallbacks = mergedCallbacks;
            }

            // Only proceed with tool calling if we have enabled callbacks
            if (!enabledCallbacks.isEmpty() && ToolCallingChatOptions.isInternalToolExecutionEnabled(options)) {
                // Use tool calling engine
                ToolCallingEngine toolEngine = new ToolCallingEngine(
                        llmService,
                        modelHandle,
                        enabledCallbacks
                );
                return toolEngine.executeToolCalling(
                        messages,
                        conversation -> generateWithStopSequences(conversation, samplerConfig, genConfig),
                        options,
                        toolOptions.getToolContext()
                );
            }
        }

        // Standard generation without tools
        String content = generateWithStopSequences(messages, samplerConfig, genConfig);

        // Wrap in Spring AI response
        Generation generation = new Generation(new AssistantMessage(content));
        return new ChatResponse(List.of(generation));
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        // Merge options
        ChatOptions options = mergeOptions(prompt.getOptions());

        // Check for tool calling - not supported in streaming mode
        if (options instanceof ToolCallingChatOptions toolOptions) {
            Set<String> toolNames = toolOptions.getToolNames();
            List<ToolCallback> promptToolCallbacks = toolOptions.getToolCallbacks();

            // Check if tools are actually enabled
            boolean hasTools = (toolNames != null && !toolNames.isEmpty()) ||
                    (promptToolCallbacks != null && !promptToolCallbacks.isEmpty()) ||
                    !this.toolCallbacks.isEmpty();

            if (hasTools && ToolCallingChatOptions.isInternalToolExecutionEnabled(options)) {
                return Flux.error(new UnsupportedOperationException(
                        "Tool calling is not supported in streaming mode. " +
                                "Use call() instead for tool-enabled requests."
                ));
            }
        }

        // Translate messages
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map to sampler config
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        // Extract stop sequences and token limit
        GenerationConfig genConfig = new GenerationConfig(options);

        return Flux.create(sink -> {
            try {
                generateText(messages, samplerConfig, genConfig, sink::isCancelled, text -> {
                    // Empty while a character or a possible stop sequence is incomplete
                    if (!text.isEmpty()) {
                        sink.next(new ChatResponse(List.of(new Generation(new AssistantMessage(text)))));
                    }
                });

                sink.complete();

            } catch (Exception e) {
                sink.error(e);
            }
        });
    }

    /**
     * Generate text with stop sequence support
     */
    private String generateWithStopSequences(
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            GenerationConfig config) {

        StringBuilder result = new StringBuilder();
        generateText(messages, samplerConfig, config, () -> false, result::append);
        return result.toString();
    }

    /**
     * Generate text up to the first stop sequence, the token limit, or cancellation
     */
    private void generateText(
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            GenerationConfig config,
            BooleanSupplier cancelled,
            Consumer<String> output) {

        StopSequenceFilter filter = new StopSequenceFilter(config.stopSequences());
        AtomicInteger tokenCount = new AtomicInteger();

        generateUntilStopped(messages, samplerConfig, token -> {
            if (cancelled.getAsBoolean()) {
                throw new StopGenerationException();
            }

            output.accept(filter.accept(RESPONSE_MARKERS.contains(token) ? "" : token));

            // The callback runs once per token
            if (filter.isStopped() || config.limitReached(tokenCount.incrementAndGet())) {
                throw new StopGenerationException();
            }
        });

        output.accept(filter.finish());
    }

    /**
     * Generate until the model finishes or the callback throws {@link StopGenerationException}.
     * LlmService wraps exceptions thrown by the callback, so look for it in the cause chain.
     */
    private void generateUntilStopped(
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            Consumer<String> callback) {

        try {
            llmService.generateStreaming(modelHandle.getFileName(), messages, samplerConfig, callback);
        } catch (RuntimeException e) {
            for (Throwable cause = e; cause != null; cause = cause.getCause()) {
                if (cause instanceof StopGenerationException) {
                    return;
                }
            }
            throw e;
        }
    }

    /**
     * Merge prompt options with defaults
     */
    private ChatOptions mergeOptions(ChatOptions promptOptions) {
        if (promptOptions == null) {
            return defaultOptions;
        }

        // Prompt options override the defaults, which fill in whatever the prompt leaves unset
        return LlamaFFMChatOptions.fromGeneric(promptOptions, defaultOptions);
    }

    /**
     * Internal exception to signal stop generation
     */
    private static class StopGenerationException extends RuntimeException {
        // Marker exception for control flow
    }

    /**
     * Configuration for generation constraints
     */
    private record GenerationConfig(Integer maxTokens, List<String> stopSequences) {
        GenerationConfig(ChatOptions options) {
            this(
                    options != null ? options.getMaxTokens() : null,
                    options != null ? options.getStopSequences() : null
            );
        }

        boolean limitReached(int tokenCount) {
            return maxTokens != null && tokenCount >= maxTokens;
        }
    }
}
