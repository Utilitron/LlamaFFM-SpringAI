package ffm.llama.spring.autoconfigure;

import ffm.llama.spring.LlamaFFMEmbeddingOptions;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Settings of the auto-configured embedding model.
 */
@ConfigurationProperties(LlamaFFMEmbeddingProperties.PREFIX)
public class LlamaFFMEmbeddingProperties extends ModelProperties {

    static final String PREFIX = "spring.ai.llamaffm.embedding";

    /** Expected number of dimensions. A model that returns another number gives an error. */
    private Integer dimensions;

    /** Whether to cut off text that is longer than the batch size instead of giving an error. */
    private Boolean truncate;

    LlamaFFMEmbeddingOptions toOptions() {
        return LlamaFFMEmbeddingOptions.builder()
                .dimensions(dimensions)
                .truncate(truncate)
                .build();
    }

    public Integer getDimensions() {
        return dimensions;
    }

    public void setDimensions(Integer dimensions) {
        this.dimensions = dimensions;
    }

    public Boolean getTruncate() {
        return truncate;
    }

    public void setTruncate(Boolean truncate) {
        this.truncate = truncate;
    }
}
