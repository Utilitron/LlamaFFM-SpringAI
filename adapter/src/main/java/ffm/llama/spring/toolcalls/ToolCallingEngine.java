package ffm.llama.spring.toolcalls;

import ffm.llama.service.LlmService;
import ffm.llama.message.*;
import ffm.llama.spring.utils.ModelHandle;
import ffm.llama.spring.toolcalls.parsers.*;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.tool.ToolCallback;

import java.util.*;

import static ffm.llama.spring.utils.JsonUtil.formatToolsAsJson;

/**
 * Comprehensive tool calling support for llama.cpp models in Spring AI.
 * Backed by FFM and native chat templates.
 * Describes the tools to the model and parses its calls. Spring AI 2 runs the tools itself,
 * through the ToolCallingAdvisor that ChatClient adds.
 */
public class ToolCallingEngine {

    private final Map<String, ToolCallback> toolCallbacks;
    private final String templateName;
    private final ToolCallParser parser;

    /**
     * Create a tool calling engine.
     *
     * @param llmService    The underlying llama.cpp service
     * @param modelHandle   Type-safe model identifier
     * @param toolCallbacks Map of available tool callbacks
     */
    public ToolCallingEngine(LlmService llmService, ModelHandle modelHandle, Map<String, ToolCallback> toolCallbacks) {
        this.toolCallbacks = toolCallbacks;

        // Get template name from model info
        this.templateName = llmService.getModelInfo(modelHandle.getFileName()).templateName();

        // Get parser for template
        this.parser = getParserForTemplate(templateName);
    }

    /**
     * Get the template strategy for this model
     */
    private ToolCallParser getParserForTemplate(String templateName) {
        return switch (templateName.toLowerCase()) {
            case "llama3" -> new Llama3Parser(toolCallbacks.keySet());
            case "mistral-v3", "mistral-v7", "mistral-v3-tekken", "mistral-v7-tekken" -> new MistralParser();
            case "chatml", "phi3", "phi4" -> new ChatMLParser(toolCallbacks.keySet());
            case "command-r" -> new CommandRParser();
            case "deepseek2", "deepseek3" -> new DeepSeekParser(toolCallbacks.keySet());
            default -> new GenericParser(toolCallbacks.keySet());
        };
    }

    /**
     * Add the tool definitions to the conversation
     *
     * @param messages Conversation messages
     * @return a copy whose system message carries the tool definitions
     */
    public List<LlmMessage> withToolDefinitions(List<LlmMessage> messages) {
        List<LlmMessage> conversation = new ArrayList<>(messages);
        injectToolsInterface(conversation, formatToolsAsJson(toolCallbacks));
        return conversation;
    }

    /**
     * Turn model output into an assistant message, with the tool calls it asks for.
     * The text keeps the raw output, so the model sees its own call when the history comes back.
     */
    public AssistantMessage toAssistantMessage(String output) {
        List<AssistantMessage.ToolCall> toolCalls = parser.parseToolCalls(withoutThinking(output)).stream()
                .map(call -> new AssistantMessage.ToolCall(UUID.randomUUID().toString(), "function", call.name(), call.arguments()))
                .toList();
        return AssistantMessage.builder().content(output).toolCalls(toolCalls).build();
    }

    /**
     * Leave out what a reasoning model wrote while thinking. It may mention a call there without making it.
     * The opening tag can be missing, because some templates put it in the prompt.
     */
    static String withoutThinking(String output) {
        int end = output.lastIndexOf("</think>");
        String text = end == -1 ? output : output.substring(end + "</think>".length());
        int unfinished = text.indexOf("<think>");
        return unfinished == -1 ? text : text.substring(0, unfinished);
    }

    /**
     * Injects the Tools interface into the conversation history
     */
    private void injectToolsInterface(List<LlmMessage> history, String toolsJson) {
        for (int i = 0; i < history.size(); i++) {
            LlmMessage m = history.get(i);
            if (m.role() == MessageRole.SYSTEM) {
                history.set(i, new ChatMessageWithTools(m.role(), m.content(), toolsJson));
                return;
            }
        }
        // Fallback: prepend a system message if none exists
        history.addFirst(new ChatMessageWithTools(MessageRole.SYSTEM, "You are a helpful assistant with tools.", toolsJson));
    }

    /**
     * Command-R template strategy (Cohere)
     * Uses special action syntax
     * /
     static class CommandR cleaner implements ToolCallParser {

     public String cleanResponse(String response) {
     // Remove all special Command-R tags
     String cleaned = response.replaceAll("<\\|START_THINKING\\|>.*?<\\|END_THINKING\\|>", "");
     cleaned = cleaned.replaceAll("<\\|START_ACTION\\|>.*?<\\|END_ACTION\\|>", "");
     cleaned = cleaned.replaceAll("<\\|START_RESPONSE\\|>|</?\\|START_RESPONSE\\|>", "");
     cleaned = cleaned.replaceAll("<\\|END_RESPONSE\\|>", "");
     cleaned = cleaned.replaceAll("<\\|END_OF_TURN_TOKEN\\|>", "");
     cleaned = cleaned.replaceAll("<\\|START_OF_TURN_TOKEN\\|><\\|CHATBOT_TOKEN\\|>", "");
     return cleaned.trim();
     }    }
     */
}