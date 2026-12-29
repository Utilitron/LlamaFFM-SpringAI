package ffm.llama.spring;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.prompt.ChatOptions;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class LlamaFFMChatOptionsTest {

    private final LlamaFFMChatOptions full = LlamaFFMChatOptions.builder()
            .model("m").temperature(0.5).topP(0.8).topK(20).maxTokens(9).stopSequences(List.of("x"))
            .toolContext(Map.of("k", "v")).minP(0.1f).greedy(true).seed(3).build();

    @Test
    @DisplayName("mutate should keep every option")
    void mutateShouldKeepEverything() {
        assertEquals(full, full.mutate().build());
        assertNotEquals(full, full.mutate().seed(4).build());
    }

    @Test
    @DisplayName("combineWith should override only what is set")
    void combineShouldOverrideWhatIsSet() {
        LlamaFFMChatOptions merged = full.mutate()
                .combineWith(LlamaFFMChatOptions.builder().temperature(0.9).seed(5)).build();
        assertEquals(0.9, merged.getTemperature());
        assertEquals(5, merged.getSeed());
        assertEquals(0.1f, merged.getMinP());
        assertTrue(merged.isGreedy());
    }

    @Test
    @DisplayName("fromGeneric should fall back to the defaults")
    void fromGenericShouldUseDefaults() {
        LlamaFFMChatOptions merged = LlamaFFMChatOptions.fromGeneric(ChatOptions.builder().topK(5).build(), full);
        assertEquals(5, merged.getTopK());
        assertEquals(0.5, merged.getTemperature());
        assertEquals(3, merged.getSeed());
    }
}
