package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * ChatML (used by many models including Phi, Qwen, etc.)
 */
public class ChatMLParser implements ToolCallParser {

    // A Markdown code block, or a tag other than the one asked for: Qwen2.5-Coder writes <tools>, <response> or <function-call>
    private static final Pattern WRAPPED_JSON = Pattern.compile("(?:```(?:json)?|<[\\w-]+>)\\s*(?=[{\\[])");

    private final Set<String> toolNames;

    /**
     * @param toolNames names of the offered tools
     */
    public ChatMLParser(Set<String> toolNames) {
        this.toolNames = toolNames;
    }

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = ToolCallJson.afterTags(output, "<tool_call>");
        if (!calls.isEmpty()) return calls;

        calls = new ArrayList<>();
        Matcher wrapped = WRAPPED_JSON.matcher(output);
        while (wrapped.find()) {
            calls.addAll(ToolCallJson.readUnmarkedCalls(output, wrapped.end(), toolNames));
        }
        return calls.isEmpty() ? ToolCallJson.bare(output, toolNames) : calls;
    }
}
