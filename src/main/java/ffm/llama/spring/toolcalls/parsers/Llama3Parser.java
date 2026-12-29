package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.readObjects;

/**
 * Llama 3.1+: &lt;function=name&gt;{...}&lt;/function&gt;, or a bare JSON object
 */
public class Llama3Parser implements ToolCallParser {

    private static final Pattern TAG = Pattern.compile("<function=([^>]+)>\\s*(?=\\{)");

    private final Set<String> toolNames;

    /**
     * @param toolNames names of the offered tools
     */
    public Llama3Parser(Set<String> toolNames) {
        this.toolNames = toolNames;
    }

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();
        Matcher tag = TAG.matcher(output);
        while (tag.find()) {
            List<JsonNode> arguments = readObjects(output, tag.end());
            if (!arguments.isEmpty()) calls.add(new ToolCall(tag.group(1).trim(), arguments.getFirst().toString()));
        }
        return calls.isEmpty() ? ToolCallJson.unmarked(output, toolNames) : calls;
    }
}
