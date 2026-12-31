package ffm.llama.spring;

/**
 * Holds back streamed text from the point where a tool call could start, because a call is only
 * recognizable once the reply is complete.
 */
class ToolCallTextFilter {

    // Every format starts a call with a tag, a bracket, a JSON object or a code block
    private static final String CALL_STARTS = "<[{`";

    private final StringBuilder held = new StringBuilder();

    /**
     * Add the next text
     *
     * @return the part that cannot belong to a tool call, possibly empty
     */
    String accept(String text) {
        int start = 0;
        if (held.isEmpty()) {
            while (start < text.length() && CALL_STARTS.indexOf(text.charAt(start)) < 0) start++;
        }
        held.append(text, start, text.length());
        return text.substring(0, start);
    }

    /**
     * @return the text held back, possibly empty
     */
    String held() {
        return held.toString();
    }
}
