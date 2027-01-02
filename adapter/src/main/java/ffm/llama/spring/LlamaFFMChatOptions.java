package ffm.llama.spring;

import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.lang.Nullable;

import java.util.*;

/**
 * llama.cpp-specific ChatOptions extension.
 */
public class LlamaFFMChatOptions implements ChatOptions, ToolCallingChatOptions {

    // Spring AI standard fields
    private Double temperature;
    private Double topP;
    private Integer maxTokens;
    private List<String> stopSequences;
    private String model;

    // Tool/Function fields
    private Set<String> toolNames = new HashSet<>();
    private List<ToolCallback> toolCallbacks = new ArrayList<>();
    private Map<String, Object> toolContext = new HashMap<>();
    private Boolean internalToolExecutionEnabled; // null = enabled

    // llama.cpp-specific fields
    private Integer topK;
    private Float minP;
    private boolean greedy;
    private Integer seed;
    private Boolean thinking;

    private LlamaFFMChatOptions() {
        // Use builder
    }

    // Spring AI interface methods

    @Override
    public Double getTemperature() {
        return temperature;
    }

    @Override
    public Double getTopP() {
        return topP;
    }

    @Override
    public Integer getMaxTokens() {
        return maxTokens;
    }

    @Override
    public List<String> getStopSequences() {
        return stopSequences;
    }

    @Override
    public String getModel() {
        return model;
    }

    @Override
    public Double getFrequencyPenalty() {
        return 0.0;
    }

    @Override
    public Double getPresencePenalty() {
        return 0.0;
    }

    //  ToolCallingChatOptions methods

    @Override
    public Set<String> getToolNames() {
        return toolNames;
    }

    @Override
    public void setToolNames(Set<String> toolNames) {
        this.toolNames = toolNames;
    }

    @Override
    public List<ToolCallback> getToolCallbacks() {
        return toolCallbacks;
    }

    @Override
    public void setToolCallbacks(List<ToolCallback> toolCallbacks) {
        this.toolCallbacks = toolCallbacks;
    }

    @Override
    public Map<String, Object> getToolContext() {
        return toolContext;
    }

    @Override
    public void setToolContext(Map<String, Object> toolContext) {
        this.toolContext = toolContext;
    }

    @Override
    @Nullable
    public Boolean getInternalToolExecutionEnabled() {
        return internalToolExecutionEnabled;
    }

    @Override
    public void setInternalToolExecutionEnabled(Boolean internalToolExecutionEnabled) {
        this.internalToolExecutionEnabled = internalToolExecutionEnabled;
    }

    // llama.cpp-specific methods

    public Integer getTopK() {
        return topK;
    }

    public Float getMinP() {
        return minP;
    }

    public boolean isGreedy() {
        return greedy;
    }

    public Integer getSeed() {
        return seed;
    }

    /** Whether the model thinks before it answers, or null if that is not set */
    public Boolean getThinking() {
        return thinking;
    }

    @Override
    public ChatOptions copy() {
        return builder()
                .model(this.model)
                .temperature(this.temperature != null ? this.temperature : null)
                .topP(this.topP != null ? this.topP : null)
                .maxTokens(this.maxTokens)
                .stopSequences(this.stopSequences != null ? new ArrayList<>(this.stopSequences) : null)
                .toolNames(this.toolNames != null ? new HashSet<>(this.toolNames) : null)
                .toolCallbacks(this.toolCallbacks != null ? new ArrayList<>(this.toolCallbacks) : null)
                .toolContext(this.toolContext != null ? new HashMap<>(this.toolContext) : null)
                .internalToolExecutionEnabled(this.internalToolExecutionEnabled)
                .topK(this.topK)
                .minP(this.minP)
                .greedy(this.greedy)
                .seed(this.seed)
                .thinking(this.thinking)
                .build();
    }

    /**
     * Create from generic ChatOptions, merging with defaults
     */
    public static LlamaFFMChatOptions fromGeneric(ChatOptions generic, LlamaFFMChatOptions defaults) {
        Builder builder = builder();

        // Copy Spring AI standard fields
        if (generic.getModel() != null) {
            builder.model(generic.getModel());
        } else if (defaults != null && defaults.model != null) {
            builder.model(defaults.model);
        }

        if (generic.getTemperature() != null) {
            builder.temperature(generic.getTemperature());
        } else if (defaults != null && defaults.temperature != null) {
            builder.temperature(defaults.temperature);
        }

        if (generic.getTopP() != null) {
            builder.topP(generic.getTopP());
        } else if (defaults != null && defaults.topP != null) {
            builder.topP(defaults.topP);
        }

        if (generic.getMaxTokens() != null) {
            builder.maxTokens(generic.getMaxTokens());
        } else if (defaults != null && defaults.maxTokens != null) {
            builder.maxTokens(defaults.maxTokens);
        }

        if (generic.getStopSequences() != null) {
            builder.stopSequences(generic.getStopSequences());
        } else if (defaults != null && defaults.stopSequences != null) {
            builder.stopSequences(defaults.stopSequences);
        }

        // Tool fields the prompt leaves empty come from the defaults
        ToolCallingChatOptions tools = generic instanceof ToolCallingChatOptions tco ? tco : null;
        if (tools != null && tools.getToolNames() != null && !tools.getToolNames().isEmpty()) {
            builder.toolNames(tools.getToolNames());
        } else if (defaults != null) {
            builder.toolNames(defaults.toolNames);
        }
        if (tools != null && tools.getToolCallbacks() != null && !tools.getToolCallbacks().isEmpty()) {
            builder.toolCallbacks(tools.getToolCallbacks());
        } else if (defaults != null) {
            builder.toolCallbacks(defaults.toolCallbacks);
        }
        if (tools != null && tools.getToolContext() != null && !tools.getToolContext().isEmpty()) {
            builder.toolContext(tools.getToolContext());
        } else if (defaults != null) {
            builder.toolContext(defaults.toolContext);
        }
        if (tools != null && tools.getInternalToolExecutionEnabled() != null) {
            builder.internalToolExecutionEnabled(tools.getInternalToolExecutionEnabled());
        } else if (defaults != null) {
            builder.internalToolExecutionEnabled(defaults.internalToolExecutionEnabled);
        }

        // Apply llama.cpp-specific fields
        LlamaFFMChatOptions llama = generic instanceof LlamaFFMChatOptions options ? options : null;
        if (defaults != null) {
            builder.topK(defaults.topK).minP(defaults.minP).greedy(defaults.greedy).seed(defaults.seed).thinking(defaults.thinking);
        }
        if (generic.getTopK() != null) builder.topK(generic.getTopK());
        if (llama != null) {
            if (llama.minP != null) builder.minP(llama.minP);
            if (llama.seed != null) builder.seed(llama.seed);
            if (llama.thinking != null) builder.thinking(llama.thinking);
            // Other sampling settings in the prompt replace a greedy default
            boolean setsSampling = llama.temperature != null || llama.topK != null || llama.topP != null
                    || llama.minP != null || llama.seed != null;
            if (llama.greedy || setsSampling) builder.greedy(llama.greedy);
        }

        return builder.build();
    }

    /**
     * Builder for LlamaFFMChatOptions
     */
    public static Builder builder() {
        return new Builder();
    }

    public static class Builder {
        private final LlamaFFMChatOptions options = new LlamaFFMChatOptions();

        public Builder temperature(Double temperature) {
            options.temperature = temperature;
            return this;
        }

        public Builder topP(Double topP) {
            options.topP = topP;
            return this;
        }

        public Builder maxTokens(Integer maxTokens) {
            options.maxTokens = maxTokens;
            return this;
        }

        public Builder stopSequences(List<String> stopSequences) {
            options.stopSequences = stopSequences;
            return this;
        }

        public Builder toolNames(Set<String> names) {
            options.toolNames = names;
            return this;
        }

        public Builder toolCallbacks(List<ToolCallback> callbacks) {
            options.toolCallbacks = callbacks;
            return this;
        }

        public Builder toolContext(Map<String, Object> context) {
            options.toolContext = context;
            return this;
        }

        public Builder internalToolExecutionEnabled(Boolean enabled) {
            options.internalToolExecutionEnabled = enabled;
            return this;
        }

        public Builder topK(Integer topK) {
            options.topK = topK;
            return this;
        }

        public Builder minP(Float minP) {
            options.minP = minP;
            return this;
        }

        public Builder greedy(boolean greedy) {
            options.greedy = greedy;
            return this;
        }

        public Builder seed(Integer seed) {
            options.seed = seed;
            return this;
        }

        /**
         * Whether the model thinks before it answers, for models whose template can turn that on and off, such as Qwen.
         * Its thoughts then come as {@code reasoningContent} in the metadata of the answer. Without this setting, the
         * model decides, and its thoughts stay in the answer's text.
         */
        public Builder thinking(Boolean thinking) {
            options.thinking = thinking;
            return this;
        }

        public Builder model(String model) {
            options.model = model;
            return this;
        }

        public LlamaFFMChatOptions build() {
            return options;
        }
    }

    @Override
    public String toString() {
        return String.format(
                "LlamaFFMChatOptions[temp=%.2f, topP=%.2f, topK=%d, minP=%.3f, greedy=%s, thinking=%s, maxTokens=%s, stops=%s]",
                temperature != null ? temperature : 0.0,
                topP != null ? topP : 0.0,
                topK != null ? topK : 0,
                minP != null ? minP : 0.0f,
                greedy,
                thinking,
                maxTokens,
                stopSequences != null ? stopSequences.size() : 0
        );
    }
}
