package ffm.llama.spring;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class StopSequenceFilterTest {

    private static String filter(List<String> stops, String... tokens) {
        StopSequenceFilter filter = new StopSequenceFilter(stops);
        StringBuilder text = new StringBuilder();
        for (String token : tokens) {
            text.append(filter.accept(token));
            if (filter.isStopped()) break;
        }
        return text.append(filter.finish()).toString();
    }

    @Test
    @DisplayName("Should stop inside a token, between tokens, and at the earliest match")
    void shouldStopWhereverTheSequenceFalls() {
        assertEquals("d", filter(List.of("e"), "developer"));
        assertEquals("a", filter(List.of("\n"), "a\n\nb"));
        assertEquals("a", filter(List.of("END"), "aE", "N", "Dx"));
        assertEquals("a", filter(List.of("c", "b"), "abc"));
    }

    @Test
    @DisplayName("Should return held text when it is not a stop sequence")
    void shouldReleaseHeldText() {
        assertEquals("aENough", filter(List.of("END"), "aEN", "ough"));
        assertEquals("aEN", filter(List.of("END"), "aEN"));
        assertEquals("aab", filter(List.of("aac"), "a", "a", "b"));
        assertEquals("ab", filter(null, "a", "b"));
        assertEquals("ab", filter(List.of(""), "a", "b"));
    }

    @Test
    @DisplayName("Should never emit part of a stop sequence")
    void shouldHoldBackPartialMatch() {
        StopSequenceFilter filter = new StopSequenceFilter(List.of("</s>"));
        assertEquals("hi", filter.accept("hi</"));
        assertEquals("", filter.accept("s>"));
        assertTrue(filter.isStopped());
    }
}
