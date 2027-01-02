package ffm.llama.spring;

import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationResult;
import ffm.llama.message.LlmMessage;

import ffm.llama.spring.toolcalls.ToolCallingEngine;
import ffm.llama.spring.utils.ModelHandle;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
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

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiConsumer;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.Function;

/**
 * Spring AI ChatModel and StreamingChatModel implementations backed by llama.cpp via FFM bindings.
 *
 * Supports:
 * - Standard chat completion
 * - Streaming responses
 * - Tool/function calling, also while streaming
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
        LlamaFFMChatOptions options = mergeOptions(prompt.getOptions());

        // Translate Spring AI messages to LlmService format
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map ChatOptions to SamplerConfig
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        if (options.getThinking() != null) {
            return answerWithTemplate(prompt, samplerConfig, options, () -> false, (text, reasoning) -> {});
        }

        Function<List<LlmMessage>, ChatResponse> generator = conversation -> {
            StringBuilder output = new StringBuilder();
            Completion completion = generateText(conversation, samplerConfig, options, () -> false, output::append);
            return toResponse(new AssistantMessage(output.toString()), completion);
        };

        Map<String, ToolCallback> tools = enabledTools(options);
        if (tools.isEmpty()) return generator.apply(messages);
        return new ToolCallingEngine(llmService, modelHandle, tools).generate(messages, generator, options);
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        // Merge options
        LlamaFFMChatOptions options = mergeOptions(prompt.getOptions());

        // Translate messages
        List<LlmMessage> messages = MessageTranslator.translate(prompt.getInstructions());

        // Map to sampler config
        LlamaSampler.SamplerConfig samplerConfig = ChatOptionsMapper.map(options);

        Map<String, ToolCallback> tools = enabledTools(options);

        return Flux.create(sink -> {
            try {
                if (options.getThinking() != null) {
                    streamWithThoughts(sink, prompt, samplerConfig, options);
                } else if (tools.isEmpty()) {
                    Completion completion = generateText(messages, samplerConfig, options, sink::isCancelled, text -> emit(sink, text));

                    // The reason and the usage are only known at the end, so they follow the text
                    sink.next(toResponse(new AssistantMessage(""), completion));
                } else {
                    streamWithTools(sink, messages, samplerConfig, options, tools);
                }

                sink.complete();

            } catch (Exception e) {
                // Nobody is left to tell after a cancellation
                if (!sink.isCancelled()) sink.error(e);
            }
        });
    }

    /**
     * Answer through the model's own template, and run the tools that it calls
     */
    private ChatResponse answerWithTemplate(
            Prompt prompt,
            LlamaSampler.SamplerConfig samplerConfig,
            LlamaFFMChatOptions options,
            BooleanSupplier cancelled,
            BiConsumer<String, String> output) {

        Map<String, ToolCallback> tools = enabledTools(options);
        TemplateChat chat = new TemplateChat(llmService, modelHandle.getFileName(), samplerConfig, options, tools.values());
        Function<List<Message>, ChatResponse> generator = conversation -> {
            TemplateChat.Reply reply = chat.answer(conversation, cancelled, output);
            // Do not run the tools of a reply that nobody waits for
            if (cancelled.getAsBoolean()) throw new CancellationException("The stream was cancelled");
            return toResponse(reply.message(), new Completion(reply.cutOff() ? "LENGTH" : "STOP",
                    new DefaultUsage(reply.result().promptTokens(), reply.result().generatedTokens())));
        };
        if (tools.isEmpty()) return generator.apply(prompt.getInstructions());
        return new ToolCallingEngine(llmService, modelHandle, tools).runCalls(prompt.getInstructions(), generator, options);
    }

    /**
     * Stream the thoughts and the answer as they are written. The last response has all the thoughts of the last
     * reply, and its tool calls if the application runs them.
     */
    private void streamWithThoughts(FluxSink<ChatResponse> sink, Prompt prompt, LlamaSampler.SamplerConfig samplerConfig, LlamaFFMChatOptions options) {
        ChatResponse response = answerWithTemplate(prompt, samplerConfig, options, sink::isCancelled, (text, reasoning) ->
                sink.next(new ChatResponse(List.of(new Generation(AssistantMessage.builder()
                        .content(text).properties(TemplateChat.reasoning(reasoning)).build())))));
        AssistantMessage reply = response.getResult().getOutput();
        AssistantMessage last = AssistantMessage.builder()
                .content("")
                .properties(TemplateChat.reasoning(reply.getMetadata().getOrDefault(TemplateChat.REASONING, "").toString()))
                .toolCalls(reply.getToolCalls())
                .build();
        sink.next(new ChatResponse(List.of(new Generation(last, response.getResult().getMetadata())), response.getMetadata()));
    }

    /**
     * Stream the reply while the model may call tools. Text that could be a tool call waits until the model is
     * done. If it was a call, the engine runs it, and the model's next reply follows. Otherwise, it ends the stream.
     */
    private void streamWithTools(
            FluxSink<ChatResponse> sink,
            List<LlmMessage> messages,
            LlamaSampler.SamplerConfig samplerConfig,
            LlamaFFMChatOptions options,
            Map<String, ToolCallback> tools) {

        AtomicReference<ToolCallTextFilter> lastReply = new AtomicReference<>();

        ChatResponse response = new ToolCallingEngine(llmService, modelHandle, tools).generate(messages, conversation -> {
            ToolCallTextFilter filter = new ToolCallTextFilter();
            lastReply.set(filter);
            StringBuilder output = new StringBuilder();
            Completion completion = generateText(conversation, samplerConfig, options, sink::isCancelled, text -> {
                output.append(text);
                emit(sink, filter.accept(text));
            });
            // Do not run the tools of a reply that nobody waits for
            if (sink.isCancelled()) throw new CancellationException("The stream was cancelled");
            return toResponse(new AssistantMessage(output.toString()), completion);
        }, options);

        AssistantMessage rest = AssistantMessage.builder()
                .content(lastReply.get().held())
                .toolCalls(response.getResult().getOutput().getToolCalls())
                .build();
        sink.next(new ChatResponse(List.of(new Generation(rest, response.getResult().getMetadata())), response.getMetadata()));
    }

    /**
     * Send text to the stream, unless it is empty because a character or a possible stop sequence is incomplete
     */
    private static void emit(FluxSink<ChatResponse> sink, String text) {
        if (!text.isEmpty()) {
            sink.next(new ChatResponse(List.of(new Generation(new AssistantMessage(text)))));
        }
    }

    /**
     * Tools the model may call: the registered ones and those in the options, or only the named ones if there are names
     */
    private Map<String, ToolCallback> enabledTools(LlamaFFMChatOptions options) {
        Map<String, ToolCallback> tools = new HashMap<>(this.toolCallbacks);
        if (options.getToolCallbacks() != null) {
            for (ToolCallback callback : options.getToolCallbacks()) {
                tools.put(callback.getToolDefinition().name(), callback);
            }
        }
        Set<String> names = options.getToolNames();
        if (names != null && !names.isEmpty()) tools.keySet().retainAll(names);
        return tools;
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
                .finishReason(completion.finishReason())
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
