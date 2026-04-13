package ffm.llama.spring;

import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.service.LlmService.LlmMessage;

import ffm.llama.spring.toolcalls.ToolCallingEngine;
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

import java.nio.file.Paths;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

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

    private final LlmService llmService;
    private final String modelName;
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
        this.modelName = Paths.get(modelPath).getFileName().toString();
        this.defaultOptions = defaultOptions;
        this.toolCallbacks = toolCallbacks != null ? toolCallbacks : new HashMap<>();

    }

    @Override
    public LlamaFFMChatOptions getDefaultOptions() {
        return this.defaultOptions;
    }

    /**
     * Register a function callback for tool calling
     */
    public void registerTool(String name, ToolCallback callback) {
        this.toolCallbacks.put(name, callback);
    }

    /**
     * Unregister a function callback
     */
    public void unregisterFunction(String name) {
        this.toolCallbacks.remove(name);
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        // Merge options: prompt options override defaults
        ChatOptions options = mergeOptions(prompt.getOptions());

        // Translate Spring AI messages to LlmService format
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map ChatOptions to SamplerConfig
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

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
                        modelName,
                        enabledCallbacks
                );
                return toolEngine.executeToolCalling(
                        messages,
                        samplerConfig,
                        options,
                        toolOptions.getToolContext()
                );
            }
        }

        // Standard generation without tools
        GenerationConfig genConfig = new GenerationConfig(options);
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

        // Extract stop sequences
        List<String> stopSequences = options != null ? options.getStopSequences() : null;

        return Flux.create(sink -> {
            StringBuilder buffer = new StringBuilder();
            AtomicBoolean stopped = new AtomicBoolean(false);
            AtomicReference<Exception> error = new AtomicReference<>();

            try {
                llmService.generateStreaming(modelName, messages, samplerConfig, token -> {
                    if (stopped.get()) {
                        return; // Already stopped
                    }

                    buffer.append(token);

                    // Check stop sequences
                    if (shouldStop(buffer.toString(), stopSequences)) {
                        stopped.set(true);
                        sink.complete();
                        return;
                    }

                    // Emit token as ChatResponse
                    Generation generation = new Generation(new AssistantMessage(token));
                    ChatResponse response = new ChatResponse(List.of(generation));
                    sink.next(response);
                });

                // Generation completed normally
                if (!stopped.get()) {
                    sink.complete();
                }

            } catch (Exception e) {
                error.set(e);
                sink.error(e);
            }
        });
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

        llmService.generateStreaming(modelName, messages, samplerConfig, token -> {
            result.append(token);

            // Check for stop sequences
            if (detector.shouldStop(result.toString())) {
                // Remove the stop sequence from result
                String stopped = detector.removeStopSequence(result.toString());
                result.setLength(0);
                result.append(stopped);
                throw new StopGenerationException(); // Signal to stop
            }

            // Check max tokens (approximate via character count)
            if (config.maxTokens() != null && result.length() > config.maxTokens() * 4) {
                throw new StopGenerationException();
            }
        });

        return result.toString();
    }

    /**
     * Merge prompt options with defaults
     */
    private ChatOptions mergeOptions(ChatOptions promptOptions) {
        if (promptOptions == null) {
            return defaultOptions;
        }

        // If prompt has LlamaChatOptions, use it directly
        if (promptOptions instanceof LlamaFFMChatOptions) {
            return promptOptions;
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
