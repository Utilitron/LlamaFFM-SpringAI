package ffm.llama.spring;

import ffm.llama.service.LlmService;
import org.springframework.ai.chat.metadata.EmptyUsage;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.*;

import java.util.*;
import java.util.stream.IntStream;

/**
 * Spring AI EmbeddingModel implementation backed by llama.cpp.
 */
public class LlamaFFMEmbeddingModel extends AbstractEmbeddingModel {

    private final LlmService llmService;
    private final String defaultModelPath;
    private final int dimensions;

    /**
     * Create an embedding model
     *
     * @param llmService The underlying llama.cpp service
     * @param modelPath Default model path
     * @param dimensions Expected embedding dimensions
     */
    public LlamaFFMEmbeddingModel(LlmService llmService, String modelPath, int dimensions) {
        this.llmService = Objects.requireNonNull(llmService, "llmService must not be null");
        this.defaultModelPath = Objects.requireNonNull(modelPath, "modelPath must not be null");
        this.dimensions = dimensions;
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {

        if (request == null || request.getInstructions() == null || request.getInstructions().isEmpty()) {
            throw new IllegalArgumentException("EmbeddingRequest must contain at least one input");
        }

        EmbeddingOptions options = request.getOptions();

        // Resolve model (allow override)
        String effectiveModel = resolveModel(options);

        List<String> inputs = request.getInstructions();

        List<Embedding> embeddings = IntStream.range(0, inputs.size())
                .mapToObj(i -> embedText(inputs.get(i), i, effectiveModel))
                .toList();

        // Metadata
        Map<String, Object> metadataMap = new HashMap<>();
        metadataMap.put("dimensions", dimensions);
        metadataMap.put("input_count", inputs.size());

        EmbeddingResponseMetadata metadata = new EmbeddingResponseMetadata(effectiveModel, new EmptyUsage(), metadataMap);

        return new EmbeddingResponse(embeddings, metadata);
    }

    @Override
    public float[] embed(Document document) {
        if (document == null || document.getText() == null) {
            throw new IllegalArgumentException("Document or text is null");
        }

        return llmService.embed(defaultModelPath, document.getText());
    }

    /**
     * Embed a single text string
     */
    private Embedding embedText(String text, int index, String modelPath) {
        try {
            float[] vector = llmService.embed(modelPath, text);

            validateDimensions(vector);

            return new Embedding(vector, index);

        } catch (Exception e) {
            throw new RuntimeException(
                    "Failed to embed text: " + preview(text),
                    e
            );
        }
    }

    /**
     * Resolve model path from options or fallback
     */
    private String resolveModel(EmbeddingOptions options) {
        if (options != null && options.getModel() != null && !options.getModel().isBlank()) {
            return options.getModel();
        }
        return defaultModelPath;
    }

    /**
     * Validate embedding dimensions
     */
    private void validateDimensions(float[] vector) {
        if (vector == null) {
            throw new IllegalStateException("Embedding vector is null");
        }

        if (vector.length != dimensions) {
            throw new IllegalStateException(
                    String.format("Expected %d dimensions, got %d", dimensions, vector.length)
            );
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

        List<String> texts = documents.stream()
                .map(Document::getText)
                .toList();

        return call(new EmbeddingRequest(texts, null));
    }

    /**
     * Get embedding dimensions for this model
     */
    public int getDimensions() {
        return dimensions;
    }

    /**
     * Get default model path
     */
    public String getModelPath() {
        return defaultModelPath;
    }
}