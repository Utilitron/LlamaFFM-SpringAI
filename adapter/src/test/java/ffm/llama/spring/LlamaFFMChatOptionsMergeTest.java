package ffm.llama.spring;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LlamaFFMChatOptionsMergeTest {

    private static final LlamaFFMChatOptions DEFAULTS = LlamaFFMChatOptions.builder()
            .maxTokens(50).stopSequences(List.of("END")).topK(5).minP(0.2f).seed(7).greedy(true).build();

    @Test
    @DisplayName("Should fill in the defaults that the prompt options leave unset")
    void shouldKeepDefaults() {
        LlamaFFMChatOptions merged = LlamaFFMChatOptions.fromGeneric(LlamaFFMChatOptions.builder().maxTokens(9).build(), DEFAULTS);
        assertEquals(9, merged.getMaxTokens());
        assertEquals(List.of("END"), merged.getStopSequences());
        assertEquals(5, merged.getTopK());
        assertEquals(0.2f, merged.getMinP());
        assertEquals(7, merged.getSeed());
        assertTrue(merged.isGreedy());
    }

    @Test
    @DisplayName("Should keep the default for thinking unless the prompt sets it")
    void shouldMergeThinking() {
        LlamaFFMChatOptions thinking = LlamaFFMChatOptions.builder().thinking(true).build();
        assertNull(LlamaFFMChatOptions.fromGeneric(ChatOptions.builder().build(), DEFAULTS).getThinking());
        assertTrue(LlamaFFMChatOptions.fromGeneric(ChatOptions.builder().build(), thinking).getThinking());
        assertFalse(LlamaFFMChatOptions.fromGeneric(LlamaFFMChatOptions.builder().thinking(false).build(), thinking).getThinking());
        assertEquals(true, ((LlamaFFMChatOptions) thinking.copy()).getThinking());
    }

    @Test
    @DisplayName("Sampling settings in the prompt should replace a greedy default")
    void shouldReplaceGreedyDefault() {
        assertFalse(LlamaFFMChatOptions.fromGeneric(LlamaFFMChatOptions.builder().temperature(0.8).build(), DEFAULTS).isGreedy());
    }

    @Test
    @DisplayName("Should use topK from generic options")
    void shouldUseGenericTopK() {
        assertEquals(3, LlamaFFMChatOptions.fromGeneric(ChatOptions.builder().topK(3).build(), DEFAULTS).getTopK());
    }

    @Test
    @DisplayName("Should keep a default that turns automatic tool execution off")
    void shouldKeepToolExecutionDefault() {
        LlamaFFMChatOptions defaults = LlamaFFMChatOptions.builder().internalToolExecutionEnabled(false).build();
        LlamaFFMChatOptions merged = LlamaFFMChatOptions.fromGeneric(LlamaFFMChatOptions.builder().maxTokens(9).build(), defaults);
        assertFalse(ToolCallingChatOptions.isInternalToolExecutionEnabled(merged));
        assertTrue(ToolCallingChatOptions.isInternalToolExecutionEnabled(LlamaFFMChatOptions.builder().build()));
    }
}
