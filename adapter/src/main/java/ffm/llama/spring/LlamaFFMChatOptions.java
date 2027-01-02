package ffm.llama.spring;

import org.jspecify.annotations.Nullable;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.DefaultToolCallingChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;

import java.util.Objects;

/**
 * llama.cpp-specific ChatOptions extension.
 * Adds min-p, greedy, seed and thinking to the standard Spring AI options.
 */
public class LlamaFFMChatOptions extends DefaultToolCallingChatOptions {

    private final @Nullable Float minP;
    private final boolean greedy;
    private final @Nullable Integer seed;
    private final @Nullable Boolean thinking;

    private LlamaFFMChatOptions(Builder builder, ToolCallingChatOptions standard) {
        super(standard.getToolCallbacks(), standard.getToolContext(), standard.getModel(),
                standard.getFrequencyPenalty(), standard.getMaxTokens(), standard.getPresencePenalty(),
                standard.getStopSequences(), standard.getTemperature(), standard.getTopK(), standard.getTopP());
        this.minP = builder.minP;
        this.greedy = Boolean.TRUE.equals(builder.greedy);
        this.seed = builder.seed;
        this.thinking = builder.thinking;
    }

    public @Nullable Float getMinP() {
        return minP;
    }

    public boolean isGreedy() {
        return greedy;
    }

    public @Nullable Integer getSeed() {
        return seed;
    }

    /** Whether the model thinks before it answers, or null if that is not set */
    public @Nullable Boolean getThinking() {
        return thinking;
    }

    @Override
    public Builder mutate() {
        return copyStandard(this, builder())
                .minP(this.minP)
                .greedy(this.greedy)
                .seed(this.seed)
                .thinking(this.thinking);
    }

    /**
     * Create from generic ChatOptions, merging with defaults
     */
    public static LlamaFFMChatOptions fromGeneric(ChatOptions generic, @Nullable LlamaFFMChatOptions defaults) {
        Builder builder = defaults != null ? defaults.mutate() : builder();
        copyStandard(generic, builder);
        if (generic instanceof LlamaFFMChatOptions llama) {
            if (llama.minP != null) builder.minP(llama.minP);
            if (llama.seed != null) builder.seed(llama.seed);
            if (llama.thinking != null) builder.thinking(llama.thinking);
            // Other sampling settings in the prompt replace a greedy default
            boolean setsSampling = llama.getTemperature() != null || llama.getTopK() != null || llama.getTopP() != null
                    || llama.minP != null || llama.seed != null;
            if (llama.greedy || setsSampling) builder.greedy(llama.greedy);
        }
        return builder.build();
    }

    /**
     * Copy the standard options that are set, keeping the builder's value for the rest
     */
    private static Builder copyStandard(ChatOptions from, Builder to) {
        if (from.getModel() != null) to.model(from.getModel());
        if (from.getFrequencyPenalty() != null) to.frequencyPenalty(from.getFrequencyPenalty());
        if (from.getMaxTokens() != null) to.maxTokens(from.getMaxTokens());
        if (from.getPresencePenalty() != null) to.presencePenalty(from.getPresencePenalty());
        if (from.getStopSequences() != null) to.stopSequences(from.getStopSequences());
        if (from.getTemperature() != null) to.temperature(from.getTemperature());
        if (from.getTopK() != null) to.topK(from.getTopK());
        if (from.getTopP() != null) to.topP(from.getTopP());
        if (from instanceof ToolCallingChatOptions tools) {
            if (tools.getToolCallbacks() != null && !tools.getToolCallbacks().isEmpty()) to.toolCallbacks(tools.getToolCallbacks());
            if (tools.getToolContext() != null && !tools.getToolContext().isEmpty()) to.toolContext(tools.getToolContext());
        }
        return to;
    }

    @Override
    public boolean equals(@Nullable Object o) {
        return super.equals(o)
                && o instanceof LlamaFFMChatOptions that
                && greedy == that.greedy
                && Objects.equals(minP, that.minP)
                && Objects.equals(seed, that.seed)
                && Objects.equals(thinking, that.thinking);
    }

    @Override
    public int hashCode() {
        return Objects.hash(super.hashCode(), minP, greedy, seed, thinking);
    }

    /**
     * Builder for LlamaFFMChatOptions
     */
    public static Builder builder() {
        return new Builder();
    }

    public static class Builder extends DefaultToolCallingChatOptions.Builder<Builder> {
        private @Nullable Float minP;
        private @Nullable Boolean greedy;
        private @Nullable Integer seed;
        private @Nullable Boolean thinking;

        public Builder minP(@Nullable Float minP) {
            this.minP = minP;
            return this;
        }

        public Builder greedy(boolean greedy) {
            this.greedy = greedy;
            return this;
        }

        public Builder seed(@Nullable Integer seed) {
            this.seed = seed;
            return this;
        }

        /**
         * Whether the model thinks before it answers, for models whose template can turn that on and off, such as Qwen.
         * Its thoughts then come as {@code reasoningContent} in the metadata of the answer. Without this setting, the
         * model decides, and its thoughts stay in the answer's text.
         */
        public Builder thinking(@Nullable Boolean thinking) {
            this.thinking = thinking;
            return this;
        }

        @Override
        public Builder combineWith(ChatOptions.Builder<?> other) {
            super.combineWith(other);
            if (other instanceof Builder that) {
                if (that.minP != null) this.minP = that.minP;
                if (that.greedy != null) this.greedy = that.greedy;
                if (that.seed != null) this.seed = that.seed;
                if (that.thinking != null) this.thinking = that.thinking;
            }
            return this;
        }

        @Override
        public LlamaFFMChatOptions build() {
            return new LlamaFFMChatOptions(this, super.build());
        }
    }

    @Override
    public String toString() {
        return String.format(
                "LlamaFFMChatOptions[temp=%s, topP=%s, topK=%s, minP=%s, greedy=%s, thinking=%s, maxTokens=%s, stops=%d]",
                getTemperature(), getTopP(), getTopK(), minP, greedy, thinking, getMaxTokens(),
                getStopSequences() != null ? getStopSequences().size() : 0
        );
    }
}
