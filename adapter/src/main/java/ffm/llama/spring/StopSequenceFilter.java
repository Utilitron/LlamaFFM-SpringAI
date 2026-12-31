package ffm.llama.spring;

import java.util.List;

/**
 * Cuts generated text at the first stop sequence, wherever it falls within the tokens.
 * Text that could be the start of a stop sequence is held back until the next token decides.
 */
class StopSequenceFilter {

    private final List<String> stopSequences;
    private String held = "";
    private boolean stopped;

    StopSequenceFilter(List<String> stopSequences) {
        this.stopSequences = stopSequences == null ? List.of()
                : stopSequences.stream().filter(stop -> stop != null && !stop.isEmpty()).toList();
    }

    /**
     * Add the next token
     *
     * @return the text that is certain to come before any stop sequence, possibly empty
     */
    String accept(String token) {
        if (stopped) return "";
        String text = held + token;

        int cut = -1;
        for (String stop : stopSequences) {
            int index = text.indexOf(stop);
            if (index >= 0 && (cut < 0 || index < cut)) cut = index;
        }
        if (cut >= 0) {
            stopped = true;
            held = "";
            return text.substring(0, cut);
        }

        int keep = 0;
        for (String stop : stopSequences) {
            for (int length = Math.min(stop.length() - 1, text.length()); length > keep; length--) {
                if (text.endsWith(stop.substring(0, length))) keep = length;
            }
        }
        held = text.substring(text.length() - keep);
        return text.substring(0, text.length() - keep);
    }

    /**
     * End the text
     *
     * @return the text still held back, possibly empty
     */
    String finish() {
        String rest = held;
        held = "";
        return rest;
    }

    boolean isStopped() {
        return stopped;
    }
}
