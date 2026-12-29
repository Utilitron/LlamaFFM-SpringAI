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
 * DeepSeek's own format, or the JSON object that the tool prompt asks for
 */
public class DeepSeekParser implements ToolCallParser {

    // R1 and V3 write "function<sep>name" and a code block, and V3.1 writes "name<sep>{...}"
    private static final Pattern CALL = Pattern.compile(
            "<\uff5ctool\u2581call\u2581begin\uff5c>\\s*(?:function<\uff5ctool\u2581sep\uff5c>([\\w.-]+)\\s*(?:```(?:json)?)?|([\\w.-]+)<\uff5ctool\u2581sep\uff5c>)\\s*(?=\\{)");

    private final GenericParser generic;

    /**
     * @param toolNames names of the offered tools
     */
    public DeepSeekParser(Set<String> toolNames) {
        this.generic = new GenericParser(toolNames);
    }

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();
        Matcher call = CALL.matcher(output);
        while (call.find()) {
            List<JsonNode> arguments = readObjects(output, call.end());
            String name = call.group(1) != null ? call.group(1) : call.group(2);
            if (!arguments.isEmpty()) calls.add(new ToolCall(name, arguments.getFirst().toString()));
        }
        return calls.isEmpty() ? generic.parseToolCalls(output) : calls;
    }
}
