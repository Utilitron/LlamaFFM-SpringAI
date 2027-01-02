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

    /** Whether to keep the experts of Mixture of Experts (MoE) models in RAM, when the GPU is too small for them. */
    private Boolean cpuMoe;

    /** Number of layers, from the first on, whose experts stay in RAM. */
    private Integer cpuMoeLayers;

    /** Size in MiB of the GPU cache for experts kept in RAM, for each request that can run at the same time. Needs gpu-layers, and cpu-moe or cpu-moe-layers. Experimental. */
    private Integer moeCacheMib;

    /** Share of the MoE cache misses computed on the CPU, from 0 to 1. Experimental. */
    private Float moeCacheCpuShare;

    ModelConfig.Builder toModelConfig() {
        ModelConfig.Builder config = ModelConfig.Builder.create();
        if (contextSize != null) config.contextSize(contextSize);
        if (batchSize != null) config.batchSize(batchSize);
        if (gpuLayers != null) config.gpuLayers(gpuLayers);
        if (threads != null) config.cpuThreads(threads);
        if (flashAttention != null) config.flashAttention(flashAttention);
        if (cpuMoe != null) config.cpuMoe(cpuMoe);
        if (cpuMoeLayers != null) config.cpuMoeLayers(cpuMoeLayers);
        if (moeCacheMib != null) config.moeCacheMiB(moeCacheMib);
        if (moeCacheCpuShare != null) config.moeCacheCpuShare(moeCacheCpuShare);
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

    public Boolean getCpuMoe() {
        return cpuMoe;
    }

    public void setCpuMoe(Boolean cpuMoe) {
        this.cpuMoe = cpuMoe;
    }

    public Integer getCpuMoeLayers() {
        return cpuMoeLayers;
    }

    public void setCpuMoeLayers(Integer cpuMoeLayers) {
        this.cpuMoeLayers = cpuMoeLayers;
    }

    public Integer getMoeCacheMib() {
        return moeCacheMib;
    }

    public void setMoeCacheMib(Integer moeCacheMib) {
        this.moeCacheMib = moeCacheMib;
    }

    public Float getMoeCacheCpuShare() {
        return moeCacheCpuShare;
    }

    public void setMoeCacheCpuShare(Float moeCacheCpuShare) {
        this.moeCacheCpuShare = moeCacheCpuShare;
    }
}
