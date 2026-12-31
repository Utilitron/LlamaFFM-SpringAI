package ffm.llama.spring;

import ffm.llama.config.ModelConfig;
import ffm.llama.service.LlmService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@EnabledIf("ffm.llama.spring.LlamaFFMChatModelTest#nativeLibraryAvailable")
class LlamaFFMEmbeddingModelTest {

    private static final float[] VECTOR = {1, 2, 3};
    private LlmService service;

    @BeforeEach
    void setUp() {
        service = mock(LlmService.class);
        when(service.embed(anyString(), anyString(), anyBoolean())).thenReturn(VECTOR);
    }

    @Test
    @DisplayName("Should embed text, lists and documents with the default options")
    void shouldEmbedWithDefaults() {
        LlamaFFMEmbeddingModel model = new LlamaFFMEmbeddingModel(service, "/models/test.gguf");
        assertArrayEquals(VECTOR, model.embed("a"));
        assertEquals(2, model.embed(List.of("a", "b")).size());
        assertArrayEquals(VECTOR, model.embed(new Document("a")));
        assertEquals(3, model.dimensions());
    }

    @Test
    @DisplayName("Should report the tokens of all texts")
    void shouldReportUsage() {
        when(service.countTokens("test.gguf", "a")).thenReturn(3);
        when(service.countTokens("test.gguf", "b")).thenReturn(4);
        LlamaFFMEmbeddingModel model = new LlamaFFMEmbeddingModel(service, "/models/test.gguf");
        assertEquals(7, model.call(new EmbeddingRequest(List.of("a", "b"), null)).getMetadata().getUsage().getPromptTokens());
    }

    @Test
    @DisplayName("Should pass on the truncate option and count only the tokens it keeps")
    void shouldTruncate() {
        LlmService.ModelInfo info = mock(LlmService.ModelInfo.class);
        when(info.modelConfig()).thenReturn(ModelConfig.Builder.create().batchSize(5).build());
        when(service.getModelInfo("test.gguf")).thenReturn(info);
        when(service.countTokens("test.gguf", "a")).thenReturn(9);
        LlamaFFMEmbeddingModel model = new LlamaFFMEmbeddingModel(service, "/models/test.gguf");
        EmbeddingResponse response = model.call(new EmbeddingRequest(List.of("a"), LlamaFFMEmbeddingOptions.builder().truncate(true).build()));
        assertEquals(5, response.getMetadata().getUsage().getTotalTokens());
        verify(service).embed("test.gguf", "a", true);
    }
}
