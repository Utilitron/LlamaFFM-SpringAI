package ffm.llama.spring.toolcalls;

import ffm.llama.service.LlmService;
import ffm.llama.message.*;
import ffm.llama.spring.MessageTranslator;
import ffm.llama.spring.utils.ModelHandle;
import ffm.llama.spring.toolcalls.parsers.*;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;

import java.util.*;
import java.util.function.Function;

import static ffm.llama.spring.utils.JsonUtil.formatToolsAsJson;

/**
 * Comprehensive tool calling support for llama.cpp models in Spring AI.
 * Backed by FFM and native chat templates.
 */
public class ToolCallingEngine {

    private static final int MAX_ITERATIONS = 10;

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
     * Execute tool calling workflow with template-aware tool injection
     *
     * @param messages       Initial conversation messages
     * @param generator      Generates the reply to a conversation, applying the sampling, token and stop settings
     * @param options        Chat options (must be ToolCallingChatOptions)
     * @param toolContextMap Context map to pass to tool callbacks
     * @return Final ChatResponse after tool execution
     */
    public ChatResponse executeToolCalling(
            List<LlmMessage> messages,
            Function<List<LlmMessage>, String> generator,
            ChatOptions options,
            Map<String, Object> toolContextMap) {

        if (!(options instanceof ToolCallingChatOptions toolOptions)) {
            throw new IllegalArgumentException("Tool calling requires ToolCallingChatOptions");
        }

        // Prepare tool definitions once
        String toolsJson = formatToolsAsJson(toolCallbacks);

        // Wrap the first system message with the Tools interface to trigger native injection
        List<LlmMessage> conversationHistory = new ArrayList<>(messages);
        injectToolsInterface(conversationHistory, toolsJson);

        // Agentic loop
        int iteration = 0;
        while (iteration < MAX_ITERATIONS) {
            iteration++;

            // Generate response
            String assistantResponse = generator.apply(conversationHistory);

            // Parse tool calls
            List<ToolCall> toolCalls = parser.parseToolCalls(withoutThinking(assistantResponse));

            if (toolCalls.isEmpty()) {
                return new ChatResponse(List.of(new Generation(new AssistantMessage(assistantResponse))));
            }

            // Add assistant message with tool call intent
            conversationHistory.add(new ChatMessage(MessageRole.ASSISTANT, assistantResponse));

            // Build the ToolContext from the Map
            ToolContext toolContext = new ToolContext(toolContextMap);

            // Execute tool calls with context
            List<ToolResponseMessage.ToolResponse> toolResponses = executeTools(toolCalls, toolContext);

            // Add tool results back to history
            Message springToolMsg = ToolResponseMessage.builder().responses(toolResponses).build();

            conversationHistory.addAll(MessageTranslator.translate(List.of(springToolMsg)));
        }

        // Max iterations reached
        throw new IllegalStateException("Tool calling exceeded maximum iterations (" + MAX_ITERATIONS + ")");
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
     * Execute tool calls and collect responses
     */
    private List<ToolResponseMessage.ToolResponse> executeTools(List<ToolCall> toolCalls, ToolContext toolContext) {
        List<ToolResponseMessage.ToolResponse> responses = new ArrayList<>();

        for (ToolCall call : toolCalls) {
            ToolCallback callback = toolCallbacks.get(call.name());
            String result;
            if (callback == null) {
                result = "Error: Unknown function: " + call.name();
            } else {
                try {
                    // Execute function with context
                    // ToolCallback.call(String functionInput, Map<String, Object> context)
                    result = callback.call(call.arguments(), toolContext);
                } catch (Exception e) {
                    result = "Error executing " + call.name() + ": " + e.getMessage();
                }
            }
            responses.add(new ToolResponseMessage.ToolResponse(UUID.randomUUID().toString(), call.name(), result));
        }

        return responses;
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