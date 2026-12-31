package ffm.llama.spring.autoconfigure;

import ffm.llama.config.ModelConfig;

/**
 * Settings for loading a model. Settings left empty keep LlamaFFM's defaults.
 */
public abstract class ModelProperties {

    /** Path of the .gguf model file. The model is only set up when this is set. */
    private String modelPath;

    /** Context size in tokens. */
    private Integer contextSize;

    /** Largest number of tokens processed at once. Also the longest text an embedding model accepts. */
    private Integer batchSize;

    /** Number of layers to run on the GPU. */
    private Integer gpuLayers;

    /** Number of CPU threads. */
    private Integer threads;

    /** Whether to use flash attention. */
    private Boolean flashAttention;

    /** Number of requests that can run at the same time. Each one needs memory for its own context. */
    private Integer poolSize;

    ModelConfig.Builder toModelConfig() {
        ModelConfig.Builder config = ModelConfig.Builder.create();
        if (contextSize != null) config.contextSize(contextSize);
        if (batchSize != null) config.batchSize(batchSize);
        if (gpuLayers != null) config.gpuLayers(gpuLayers);
        if (threads != null) config.cpuThreads(threads);
        if (flashAttention != null) config.flashAttention(flashAttention);
        return config;
    }

    public String getModelPath() {
        return modelPath;
    }

    public void setModelPath(String modelPath) {
        this.modelPath = modelPath;
    }

    public Integer getContextSize() {
        return contextSize;
    }

    public void setContextSize(Integer contextSize) {
        this.contextSize = contextSize;
    }

    public Integer getBatchSize() {
        return batchSize;
    }

    public void setBatchSize(Integer batchSize) {
        this.batchSize = batchSize;
    }

    public Integer getGpuLayers() {
        return gpuLayers;
    }

    public void setGpuLayers(Integer gpuLayers) {
        this.gpuLayers = gpuLayers;
    }

    public Integer getThreads() {
        return threads;
    }

    public void setThreads(Integer threads) {
        this.threads = threads;
    }

    public Boolean getFlashAttention() {
        return flashAttention;
    }

    public void setFlashAttention(Boolean flashAttention) {
        this.flashAttention = flashAttention;
    }

    public Integer getPoolSize() {
        return poolSize;
    }

    public void setPoolSize(Integer poolSize) {
        this.poolSize = poolSize;
    }
}
