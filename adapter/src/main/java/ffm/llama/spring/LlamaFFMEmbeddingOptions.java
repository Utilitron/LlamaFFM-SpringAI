package ffm.llama.spring;

import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.lang.Nullable;

import java.util.Objects;

/**
 * llama.cpp-specific EmbeddingOptions extension.
 * Provides control over pooling strategy, context size, and truncation.
 */
public class LlamaFFMEmbeddingOptions implements EmbeddingOptions {

    // Spring AI standard fields
    private String model;
    private Integer dimensions;

    // llama.cpp-specific embedding fields
    private Integer poolingType;
    private Integer contextSize;
    private Boolean truncate;
    private Integer batchSize;

    private LlamaFFMEmbeddingOptions() {
        // Use builder
    }

    // Spring AI interface methods

    @Override
    @Nullable
    public String getModel() {
        return model;
    }

    // llama.cpp-specific methods

    @Nullable
    public Integer getDimensions() {
        return dimensions;
    }

    @Nullable
    public Integer getPoolingType() {
        return poolingType;
    }

    @Nullable
    public Integer getContextSize() {
        return contextSize;
    }

    @Nullable
    public Boolean getTruncate() {
        return truncate;
    }

    @Nullable
    public Integer getBatchSize() {
        return batchSize;
    }

    /**
     * Creates a copy of these options.
     */
    public LlamaFFMEmbeddingOptions copy() {
        return builder()
                .model(this.model)
                .dimensions(this.dimensions)
                .poolingType(this.poolingType)
                .contextSize(this.contextSize)
                .truncate(this.truncate)
                .batchSize(this.batchSize)
                .build();
    }

    /**
     * Create from generic EmbeddingOptions, merging with defaults
     */
    public static LlamaFFMEmbeddingOptions fromGeneric(@Nullable EmbeddingOptions generic,
                                                       @Nullable LlamaFFMEmbeddingOptions defaults) {
        Builder builder = builder();

        // Copy Spring AI standard fields
        if (generic != null && generic.getModel() != null) {
            builder.model(generic.getModel());
        } else if (defaults != null && defaults.model != null) {
            builder.model(defaults.model);
        }
        if (generic != null && generic.getDimensions() != null) {
            builder.dimensions(generic.getDimensions());
        } else if (defaults != null && defaults.dimensions != null) {
            builder.dimensions(defaults.dimensions);
        }

        // If generic is already LlamaFFMEmbeddingOptions, copy llama.cpp-specific fields
        if (generic instanceof LlamaFFMEmbeddingOptions opts) {
            if (opts.poolingType != null) builder.poolingType(opts.poolingType);
            if (opts.contextSize != null) builder.contextSize(opts.contextSize);
            if (opts.truncate != null) builder.truncate(opts.truncate);
            if (opts.batchSize != null) builder.batchSize(opts.batchSize);
        }

        // Apply defaults for any missing fields
        if (defaults != null) {
            if (builder.options.poolingType == null) builder.poolingType(defaults.poolingType);
            if (builder.options.contextSize == null) builder.contextSize(defaults.contextSize);
            if (builder.options.truncate == null) builder.truncate(defaults.truncate);
            if (builder.options.batchSize == null) builder.batchSize(defaults.batchSize);
        }

        return builder.build();
    }

    /**
     * Builder for LlamaFFMEmbeddingOptions
     */
    public static Builder builder() {
        return new Builder();
    }

    public static class Builder {
        private final LlamaFFMEmbeddingOptions options = new LlamaFFMEmbeddingOptions();

        public Builder dimensions(Integer dimensions) {
            options.dimensions = dimensions;
            return this;
        }

        public Builder poolingType(Integer poolingType) {
            options.poolingType = poolingType;
            return this;
        }

        public Builder contextSize(Integer contextSize) {
            options.contextSize = contextSize;
            return this;
        }

        public Builder truncate(Boolean truncate) {
            options.truncate = truncate;
            return this;
        }

        public Builder batchSize(Integer batchSize) {
            options.batchSize = batchSize;
            return this;
        }

        public Builder model(String model) {
            options.model = model;
            return this;
        }

        public LlamaFFMEmbeddingOptions build() {
            return options;
        }
    }

    @Override
    public String toString() {
        return String.format(
                "LlamaFFMEmbeddingOptions[model=%s, dims=%d, pooling=%d, ctx=%d, truncate=%s, batch=%d]",
                model != null ? model : "default",
                dimensions != null ? dimensions : -1,
                poolingType != null ? poolingType : -1,
                contextSize != null ? contextSize : -1,
                truncate != null ? truncate : false,
                batchSize != null ? batchSize : 512
        );
    }
}
