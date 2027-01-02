package ffm.llama.spring.autoconfigure;

import ffm.llama.spring.LlamaFFMChatOptions;
import org.springframework.boot.context.properties.ConfigurationProperties;

import java.util.List;

/**
 * Settings of the auto-configured chat model.
 */
@ConfigurationProperties(LlamaFFMChatProperties.PREFIX)
public class LlamaFFMChatProperties extends ModelProperties {

    static final String PREFIX = "spring.ai.llamaffm.chat";

    /** Sampling temperature. */
    private Double temperature;

    /** Top-p sampling threshold. */
    private Double topP;

    /** Number of most likely tokens to sample from. */
    private Integer topK;

    /** Lowest probability of a token, relative to the most likely one. */
    private Float minP;

    /** Always take the most likely token. */
    private Boolean greedy;

    /** Seed for repeatable sampling. */
    private Integer seed;

    /** Largest number of tokens in a reply. Without it, a model that never ends its reply keeps generating. */
    private Integer maxTokens;

    /** Texts that end the reply. */
    private List<String> stopSequences;

    /** Whether the model thinks before it answers. Without it, the model decides, and its thoughts stay in the answer. */
    private Boolean thinking;

    LlamaFFMChatOptions toOptions() {
        return LlamaFFMChatOptions.builder()
                .temperature(temperature)
                .topP(topP)
                .topK(topK)
                .minP(minP)
                .greedy(Boolean.TRUE.equals(greedy))
                .seed(seed)
                .maxTokens(maxTokens)
                .stopSequences(stopSequences)
                .thinking(thinking)
                .build();
    }

    public Double getTemperature() {
        return temperature;
    }

    public void setTemperature(Double temperature) {
        this.temperature = temperature;
    }

    public Double getTopP() {
        return topP;
    }

    public void setTopP(Double topP) {
        this.topP = topP;
    }

    public Integer getTopK() {
        return topK;
    }

    public void setTopK(Integer topK) {
        this.topK = topK;
    }

    public Float getMinP() {
        return minP;
    }

    public void setMinP(Float minP) {
        this.minP = minP;
    }

    public Boolean getGreedy() {
        return greedy;
    }

    public void setGreedy(Boolean greedy) {
        this.greedy = greedy;
    }

    public Integer getSeed() {
        return seed;
    }

    public void setSeed(Integer seed) {
        this.seed = seed;
    }

    public Integer getMaxTokens() {
        return maxTokens;
    }

    public void setMaxTokens(Integer maxTokens) {
        this.maxTokens = maxTokens;
    }

    public List<String> getStopSequences() {
        return stopSequences;
    }

    public void setStopSequences(List<String> stopSequences) {
        this.stopSequences = stopSequences;
    }

    public Boolean getThinking() {
        return thinking;
    }

    public void setThinking(Boolean thinking) {
        this.thinking = thinking;
    }
}
