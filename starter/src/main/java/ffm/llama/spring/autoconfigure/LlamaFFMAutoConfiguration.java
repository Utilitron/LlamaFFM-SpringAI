package ffm.llama.spring.autoconfigure;

import ffm.llama.config.ModelConfig;
import ffm.llama.service.LlmService;
import ffm.llama.spring.LlamaFFMChatModel;
import ffm.llama.spring.LlamaFFMEmbeddingModel;
import org.springframework.ai.model.SpringAIModelProperties;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.AnyNestedCondition;
import org.springframework.boot.autoconfigure.condition.ConditionOutcome;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.SpringBootCondition;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.ConditionContext;
import org.springframework.context.annotation.Conditional;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.PropertySource;
import org.springframework.core.type.AnnotatedTypeMetadata;
import org.springframework.util.StringUtils;

/**
 * Sets up a chat model and an embedding model, each when the path of its model file is set.
 */
@AutoConfiguration
@EnableConfigurationProperties({LlamaFFMChatProperties.class, LlamaFFMEmbeddingProperties.class})
public class LlamaFFMAutoConfiguration {

    // The value of spring.ai.model.chat and spring.ai.model.embedding that selects these models
    private static final String PROVIDER = "llamaffm";

    // Creating the service loads llama.cpp, so leave that out when no model is set up
    @Bean
    @ConditionalOnMissingBean
    @Conditional(OnAnyModel.class)
    LlmService llmService() {
        return new LlmService();
    }

    @Bean
    @ConditionalOnMissingBean
    @Conditional(OnChatModel.class)
    LlamaFFMChatModel llamaFFMChatModel(LlmService llmService, LlamaFFMChatProperties properties) {
        String model = load(llmService, properties, properties.toModelConfig().build());
        return new LlamaFFMChatModel(llmService, model, properties.toOptions());
    }

    @Bean
    @ConditionalOnMissingBean
    @Conditional(OnEmbeddingModel.class)
    LlamaFFMEmbeddingModel llamaFFMEmbeddingModel(LlmService llmService, LlamaFFMEmbeddingProperties properties) {
        String model = load(llmService, properties, properties.toModelConfig().embeddings(true).build());
        return new LlamaFFMEmbeddingModel(llmService, model, properties.toOptions());
    }

    private static String load(LlmService service, ModelProperties properties, ModelConfig config) {
        return properties.getPoolSize() == null
                ? service.loadModel(properties.getModelPath(), config)
                : service.loadModel(properties.getModelPath(), config, properties.getPoolSize());
    }

    /**
     * Defaults for properties of Spring AI. A property source added this way comes last, so the application's settings win.
     */
    @Configuration(proxyBeanMethods = false)
    @Conditional(OnChatModel.class)
    @PropertySource("classpath:ffm/llama/spring/autoconfigure/defaults.properties")
    static class ToolCallDefaults {}

    /**
     * Matches when the model path is set and spring.ai.model.* does not select another provider
     */
    abstract static class OnModel extends SpringBootCondition {

        private final String pathProperty;
        private final String providerProperty;

        OnModel(String prefix, String providerProperty) {
            this.pathProperty = prefix + ".model-path";
            this.providerProperty = providerProperty;
        }

        @Override
        public ConditionOutcome getMatchOutcome(ConditionContext context, AnnotatedTypeMetadata metadata) {
            String provider = context.getEnvironment().getProperty(providerProperty, PROVIDER);
            if (!provider.equalsIgnoreCase(PROVIDER)) {
                return ConditionOutcome.noMatch(providerProperty + " is " + provider);
            }
            return StringUtils.hasText(context.getEnvironment().getProperty(pathProperty))
                    ? ConditionOutcome.match(pathProperty + " is set")
                    : ConditionOutcome.noMatch(pathProperty + " is not set");
        }
    }

    static class OnChatModel extends OnModel {
        OnChatModel() {
            super(LlamaFFMChatProperties.PREFIX, SpringAIModelProperties.CHAT_MODEL);
        }
    }

    static class OnEmbeddingModel extends OnModel {
        OnEmbeddingModel() {
            super(LlamaFFMEmbeddingProperties.PREFIX, SpringAIModelProperties.EMBEDDING_MODEL);
        }
    }

    static class OnAnyModel extends AnyNestedCondition {

        OnAnyModel() {
            super(ConfigurationPhase.REGISTER_BEAN);
        }

        @Conditional(OnChatModel.class)
        static class Chat {}

        @Conditional(OnEmbeddingModel.class)
        static class Embedding {}
    }
}
