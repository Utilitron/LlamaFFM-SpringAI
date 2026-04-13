package ffm.llama.spring;

import ffm.llama.sampling.LlamaSampler;
import org.springframework.ai.chat.prompt.ChatOptions;

/**
 * Maps Spring AI ChatOptions to llama.cpp SamplerConfig.
 */
public class ChatOptionsMapper {

    // Default values for llama.cpp-specific parameters
    private static final int DEFAULT_TOP_K = 40;
    private static final float DEFAULT_MIN_P = 0.05f;
    private static final float DEFAULT_TEMPERATURE = 0.7f;
    private static final float DEFAULT_TOP_P = 0.9f;

    /**
     * Map ChatOptions to SamplerConfig
     *
     * @param options Spring AI chat options (null = balanced defaults)
     * @return llama.cpp sampler configuration
     */
    public static LlamaSampler.SamplerConfig map(ChatOptions options) {
        if (options == null) {
            return LlamaSampler.SamplerConfig.balanced();
        }

        // If this is our native LlamaChatOptions, use full control
        if (options instanceof LlamaFFMChatOptions llamaOptions) {
            return mapNative(llamaOptions);
        }

        // Generic Spring AI ChatOptions - map what we can
        return mapGeneric(options);
    }

    /**
     * Map native LlamaChatOptions (full control)
     */
    private static LlamaSampler.SamplerConfig mapNative(LlamaFFMChatOptions options) {
        return LlamaSampler.SamplerConfig.builder()
                .temperature(options.getTemperature() != null ? options.getTemperature().floatValue() : DEFAULT_TEMPERATURE)
                .topP(options.getTopP() != null ? options.getTopP().floatValue() : DEFAULT_TOP_P)
                .topK(options.getTopK() != null ? options.getTopK() : DEFAULT_TOP_K)
                .minP(options.getMinP() != null ? options.getMinP() : DEFAULT_MIN_P)
                .greedy(options.isGreedy())
                .seed(options.getSeed() != null ? options.getSeed() : (int) System.currentTimeMillis())
                .build();
    }

    /**
     * Map generic ChatOptions (partial control)
     */
    private static LlamaSampler.SamplerConfig mapGeneric(ChatOptions options) {
        float temperature = options.getTemperature() != null
                ? options.getTemperature().floatValue()
                : DEFAULT_TEMPERATURE;

        float topP = options.getTopP() != null
                ? options.getTopP().floatValue()
                : DEFAULT_TOP_P;

        // Spring AI doesn't expose topK or minP, so use defaults
        return LlamaSampler.SamplerConfig.builder()
                .temperature(temperature)
                .topP(topP)
                .topK(DEFAULT_TOP_K)      // Not in Spring AI - use sensible default
                .minP(DEFAULT_MIN_P)      // Not in Spring AI - use sensible default
                .greedy(false)            // Spring AI doesn't have greedy flag
                .seed((int) System.currentTimeMillis())
                .build();
    }

    /**
     * Check if temperature indicates greedy sampling
     * (Some systems use temperature=0 to mean greedy)
     */
    private static boolean isGreedyTemperature(float temperature) {
        return Math.abs(temperature) < 0.01f;
    }
}