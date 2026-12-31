package ffm.llama.spring;

import ffm.llama.service.LlmService;
import ffm.llama.spring.utils.ModelHandle;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.*;

import java.util.*;
import java.util.stream.IntStream;

/**
 * Spring AI EmbeddingModel implementation backed by llama.cpp.
 */
public class LlamaFFMEmbeddingModel extends AbstractEmbeddingModel {

    private final LlmService llmService;
    private final ModelHandle modelHandle;
    private final LlamaFFMEmbeddingOptions defaultOptions;

    /**
     * Create an embedding model
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Default model path (will be normalized to filename)
     */
    public LlamaFFMEmbeddingModel(LlmService llmService, String modelPath) {
        this(llmService, modelPath, LlamaFFMEmbeddingOptions.builder().build());
    }


    /**
     * Create an embedding model
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Default model path (will be normalized to filename)
     * @param dimensions Expected embedding dimensions
     */
    public LlamaFFMEmbeddingModel(LlmService llmService, String modelPath, int dimensions) {
        this(llmService, modelPath, LlamaFFMEmbeddingOptions.builder().dimensions(dimensions).build());
    }

    /**
     * Create an embedding model
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Default model path (will be normalized to filename)
     * @param defaultOptions Default embedding options
     */
    public LlamaFFMEmbeddingModel(LlmService llmService, String modelPath, LlamaFFMEmbeddingOptions defaultOptions) {
        this.llmService = Objects.requireNonNull(llmService, "llmService must not be null");
        this.modelHandle = ModelHandle.fromPath(Objects.requireNonNull(modelPath, "modelPath must not be null"));
        this.defaultOptions = defaultOptions;
    }

    public LlamaFFMEmbeddingOptions getDefaultOptions() {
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
    public EmbeddingResponse call(EmbeddingRequest request) {
        if (request == null || request.getInstructions() == null || request.getInstructions().isEmpty()) {
            throw new IllegalArgumentException("EmbeddingRequest must contain at least one input");
        }

        // Merge request options with defaults (same pattern as ChatModel)
        EmbeddingOptions mergedOptions = mergeOptions(request.getOptions());

        List<String> inputs = request.getInstructions();

        List<Embedding> embeddings = IntStream.range(0, inputs.size())
                .mapToObj(i -> embedText(inputs.get(i), i, modelHandle, mergedOptions))
                .toList();

        // Metadata
        Map<String, Object> metadataMap = new HashMap<>();
        metadataMap.put("dimensions", mergedOptions.getDimensions() != null ? mergedOptions.getDimensions() : -1);
        metadataMap.put("input_count", inputs.size());

        if (mergedOptions instanceof LlamaFFMEmbeddingOptions llamaFFMEmbeddingOptions) {
            // Spring AI's metadata does not accept null values
            if (llamaFFMEmbeddingOptions.getPoolingType() != null) {
                metadataMap.put("pooling_type", llamaFFMEmbeddingOptions.getPoolingType());
            }
            if (llamaFFMEmbeddingOptions.getContextSize() != null) {
                metadataMap.put("context_size", llamaFFMEmbeddingOptions.getContextSize());
            }
        }

        // Use model filename in metadata
        EmbeddingResponseMetadata metadata = new EmbeddingResponseMetadata(modelHandle.getFileName(), countTokens(inputs, mergedOptions), metadataMap);

        return new EmbeddingResponse(embeddings, metadata);
    }

    @Override
    public float[] embed(Document document) {
        if (document == null || document.getText() == null) {
            throw new IllegalArgumentException("Document or text is null");
        }

        return embedText(document.getText(), 0, modelHandle, defaultOptions).getOutput();
    }

    /**
     * Embed a single text string
     */
    private Embedding embedText(String text, int index, ModelHandle modelHandle, EmbeddingOptions options) {
        try {
            // TODO: extend LlmService.embed to accept EmbeddingOptions (pooling, context size)
            float[] vector = llmService.embed(modelHandle.getFileName(), text, isTruncate(options));

            validateDimensions(vector, options);

            return new Embedding(vector, index);

        } catch (Exception e) {
            throw new RuntimeException("Failed to embed text: " + preview(text), e);
        }
    }

    private static boolean isTruncate(EmbeddingOptions options) {
        return options instanceof LlamaFFMEmbeddingOptions llamaOptions && Boolean.TRUE.equals(llamaOptions.getTruncate());
    }

    /**
     * Count the tokens the model read. Truncated text counts up to the batch size, where LlmService cuts it off.
     */
    private Usage countTokens(List<String> inputs, EmbeddingOptions options) {
        String model = modelHandle.getFileName();
        int limit = isTruncate(options) ? llmService.getModelInfo(model).modelConfig().getBatchSize() : Integer.MAX_VALUE;
        int tokens = inputs.stream().mapToInt(text -> Math.min(limit, llmService.countTokens(model, text))).sum();
        return new DefaultUsage(tokens, 0);
    }

    /**
     * Merge prompt options with defaults
     */
    private EmbeddingOptions mergeOptions(EmbeddingOptions promptOptions) {
        if (promptOptions == null) {
            return defaultOptions;
        }

        // Request options override the defaults, which fill in whatever the request leaves unset
        return LlamaFFMEmbeddingOptions.fromGeneric(promptOptions, defaultOptions);
    }

    /**
     * Validate embedding dimensions
     */
    private void validateDimensions(float[] vector, EmbeddingOptions options) {
        if (vector == null) {
            throw new IllegalStateException("Embedding vector is null");
        }

        int expectedDims = options.getDimensions() != null ? options.getDimensions() : -1;
        if (expectedDims > 0 && vector.length != expectedDims) {
            throw new IllegalStateException(String.format("Expected %d dimensions but got %d. Check model and pooling type.", expectedDims, vector.length));
        }

    }

    /**
     * Safe preview of text for error messages
     */
    private String preview(String text) {
        if (text == null) return "null";
        return text.substring(0, Math.min(50, text.length()));
    }

    /**
     * Convenience method for embedding documents
     */
    public EmbeddingResponse embedDocuments(List<Document> documents) {
        if (documents == null || documents.isEmpty()) {
            throw new IllegalArgumentException("Documents list is empty");
        }

        List<String> texts = documents.stream().map(Document::getText).toList();
        return call(new EmbeddingRequest(texts, null));
    }

}