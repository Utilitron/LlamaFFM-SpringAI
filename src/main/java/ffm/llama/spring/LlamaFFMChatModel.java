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
import org.springframework.ai.tool.ToolCallback;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

/**
 * Spring AI ChatModel and StreamingChatModel implementations backed by llama.cpp via FFM bindings.
 *
 * Supports:
 * - Standard chat completion
 * - Streaming responses
 * - Tool/function calling: returns the model's tool calls, which ChatClient executes
 * - Stop sequences
 * - Temperature, top-p, top-k, min-p sampling
 */
public class LlamaFFMChatModel implements ChatModel, StreamingChatModel {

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

        GenerationConfig genConfig = new GenerationConfig(options);

        // With tools, describe them to the model and return any calls it makes
        if (hasTools(options)) {
            ToolCallingEngine toolEngine = new ToolCallingEngine(llmService, modelHandle, callbacksByName(options));
            String output = generateWithStopSequences(toolEngine.withToolDefinitions(messages), samplerConfig, genConfig);
            return new ChatResponse(List.of(new Generation(toolEngine.toAssistantMessage(output))));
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
        LlamaFFMChatOptions options = mergeOptions(prompt.getOptions());

        // A tool call is only recognizable once complete, so send tool-enabled responses in one piece
        if (hasTools(options)) {
            return Mono.fromCallable(() -> call(prompt)).flux();
        }

        // Translate messages
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map to sampler config
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        // Extract stop sequences and token limit
        GenerationConfig genConfig = new GenerationConfig(options);

        return Flux.create(sink -> {
            StringBuilder buffer = new StringBuilder();
            AtomicInteger tokenCount = new AtomicInteger();

            try {
                generateUntilStopped(messages, samplerConfig, token -> {
                    // End native generation when the subscriber cancels
                    if (sink.isCancelled()) {
                        throw new StopGenerationException();
                    }

                    buffer.append(token);

                    // Check stop sequences
                    if (shouldStop(buffer.toString(), genConfig.stopSequences())) {
                        throw new StopGenerationException();
                    }

                    // Emit token as ChatResponse
                    Generation generation = new Generation(new AssistantMessage(token));
                    ChatResponse response = new ChatResponse(List.of(generation));
                    sink.next(response);

                    if (genConfig.limitReached(tokenCount.incrementAndGet())) {
                        throw new StopGenerationException();
                    }
                });

                sink.complete();

            } catch (Exception e) {
                sink.error(e);
            }
        });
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
     * Check if buffer ends with any stop sequence
     */
    private boolean shouldStop(String buffer, List<String> stopSequences) {
        if (stopSequences == null || stopSequences.isEmpty()) {
            return false;
        }

        for (String stop : stopSequences) {
            if (buffer.endsWith(stop)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Generate text with stop sequence support
     */
    private String generateWithStopSequences(
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            GenerationConfig config) {

        StringBuilder result = new StringBuilder();
        StopSequenceDetector detector = new StopSequenceDetector(config.stopSequences());
        AtomicInteger tokenCount = new AtomicInteger();

        generateUntilStopped(messages, samplerConfig, token -> {
            result.append(token);

            // Check for stop sequences
            if (detector.shouldStop(result.toString())) {
                // Remove the stop sequence from result
                String stopped = detector.removeStopSequence(result.toString());
                result.setLength(0);
                result.append(stopped);
                throw new StopGenerationException(); // Signal to stop
            }

            // The callback runs once per token
            if (config.limitReached(tokenCount.incrementAndGet())) {
                throw new StopGenerationException();
            }
        });

        return result.toString();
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
    private LlamaFFMChatOptions mergeOptions(ChatOptions promptOptions) {
        if (promptOptions == null) {
            return defaultOptions;
        }

        // If prompt has LlamaChatOptions, use it directly
        if (promptOptions instanceof LlamaFFMChatOptions llamaOptions) {
            return llamaOptions;
        }

        // Otherwise merge generic ChatOptions with our defaults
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

    /**
     * Detects stop sequences in streaming output
     */
    private static class StopSequenceDetector {
        private final List<String> stopSequences;

        StopSequenceDetector(List<String> stopSequences) {
            this.stopSequences = stopSequences != null ? stopSequences : List.of();
        }

        boolean shouldStop(String buffer) {
            if (stopSequences.isEmpty()) {
                return false;
            }

            for (String stop : stopSequences) {
                if (buffer.endsWith(stop)) {
                    return true;
                }
            }
            return false;
        }

        String removeStopSequence(String buffer) {
            for (String stop : stopSequences) {
                if (buffer.endsWith(stop)) {
                    return buffer.substring(0, buffer.length() - stop.length());
                }
            }
            return buffer;
        }
    }
}
