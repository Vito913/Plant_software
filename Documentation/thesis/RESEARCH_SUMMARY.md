# Plant Software Research Summary

This document summarizes the key findings, methodologies, and outputs from the emotionally-aware plant monitoring system research project.

## Project Overview

### Core Research Question

The thesis explores the development of an emotionally aware AI agent system for plant monitoring, implementing the PAD (Pleasure-Arousal-Dominance) emotional model to create more engaging interactions between plants and their caretakers.

### Main Contributions

- Novel implementation of PAD emotional model in plant monitoring agents
- Integration of real-time sensor data with emotional state management
- Comprehensive evaluation of different agent architectures with varying emotional capabilities
- Mathematical framework for emotional decay and stability modeling

---

## System Architecture

### Layer 0: The Plant (Roberta Tyme)

- **Subject**: Basil plant named "Roberta Tyme"
- **Choice rationale**: Requires attention and care, provides rich interaction data
- **Name origin**: Based on DistilRoBERTa-base model used for emotional processing

### Layer 1: Hardware Components

#### Microcontrollers

- **Primary device**: Az-Delivery NodeMCU (ESP32-based)
- **Features**: Wi-Fi capability, sufficient I/O, cost-effective alternative to Arduino
- **Processing server**: Raspberry Pi 5 (8GB RAM, ARM CPU)

#### Sensor Array

1. **DHT11**: Temperature and humidity monitoring
2. **CAP-SW-12**: Capacitive soil moisture sensor (calibrated 0-100%)
3. **BH1745**: Luminance and color detection
4. **Shock sensor**: Physical disturbance detection

#### Data Pipeline

- **Protocol**: MQTT (Message Queuing Telemetry Transport)
- **Broker**: Eclipse Mosquitto
- **Storage**: PostgreSQL database with sensor data processing

### Layer 2: Software Framework

#### Core Technologies

- **Agent Framework**: LangChain + LangGraph for workflow orchestration
- **Emotional Processing**: Custom PAD model implementation
- **Memory System**: Vector storage with emotional tagging
- **API Tools**: Environmental sensing, time awareness, memory operations

#### Agent Types Tested

Based on `agent_config.json`, 11 different agent configurations were tested:

1. **basic_agent** (Kevin) - No emotional processing
2. **post_basic** (Katya) - Post-appraisal PAD processing
3. **post_basic_text** (Katya-text) - Text-based post-appraisal
4. **pre_basic** (Trixy) - Pre-appraisal PAD processing
5. **pre_basic_text** (Trixy-text) - Text-based pre-appraisal
6. **both_basic** (Alex) - Pre and post-appraisal PAD
7. **both_basic_text** (Alex-text) - Text-based pre and post-appraisal
8. **advance_emotional** (Ian) - Advanced emotional processing with memory
9. **advance_emotional_text** (Ian-text) - Text-based advanced emotional
10. **complex** - Full complexity PAD model
11. **complex_text** - Text-based full complexity

### Layer 3: Reasoning System

- **Architecture**: Graph-based workflow with state transitions
- **Context Integration**: Multi-stream information processing (plant identity, conversation history, environmental context, emotional state, memory)
- **Decision Making**: Tool usage vs. immediate response generation
- **Output Generation**: Context-aware, personality-consistent responses

### Layer 4: Emotional Model

#### PAD Implementation

**Mathematical Framework**:

- **Pleasure (P)**: Pleasant/unpleasant range [-1.0, 1.0]
- **Arousal (A)**: Activation level range [-1.0, 1.0]
- **Dominance (D)**: Control/influence range [-1.0, 1.0]

**Emotional State Vector**: `PAD(t) = [P(t), A(t), D(t)]`

#### Emotional Dynamics

**Decay Model**:

```
PAD(t) = Σ PAD_i × e^(-λ(t-t_i))
```

Where each emotional event fades exponentially over time.

**Update Mechanism**:

```
PAD_new = PAD_old + (PAD_event - PAD_old) × intensity × (1 - emotional_stability)
```

**Smooth Transitions**:
Sigmoid function for gradual emotional changes:

```
s(t) = 1/(1 + e^(-k(t - 0.5)))
```

#### Emotion-PAD Mapping

Based on Ekman's basic emotions with established PAD coordinates:

- **Anger**: [-0.51, 0.59, 0.25]
- **Disgust**: [-0.40, 0.20, 0.10]
- **Fear**: [-0.64, 0.60, -0.42]
- **Happiness**: [0.46, 0.20, 0.15]
- **Sadness**: [-0.40, -0.20, -0.50]

---

## Agent Tool Capabilities

### Basic Tools (All Agents)

- `get_time_now`: Current system time
- `sense_environment`: Real-time sensor readings
- `get_plant_information`: Species care data from external databases

### Emotional Tools (Emotional Agents)

- `check_how_you_feel`: Introspection on current emotional state and PAD values

### Memory Tools (Ian Only)

- `recall_recent_experiences`: Recent interaction history
- `search_memories_for`: Text-based memory search
- `find_similar_emotional_moments`: Emotional pattern matching
- `deep_memory_search`: Combined text and emotional search
- `commit_to_memory`: Long-term memory storage with emotional tagging
- `retrieve_specific_knowledge`: Comprehensive knowledge retrieval

### Memory System Architecture

Four-layer memory model:

1. **Short-term**: Chat history and current events
2. **Long-term**: Stored summaries in vector storage
3. **Emotional long-term**: Memories tagged with PAD values
4. **Emotional associative**: Recall based on emotional similarity

---

## Experimental Results & Analysis

### Performance Metrics

From notebook analysis (`agent_pad_progress_over_time.ipynb`):

- **Mean execution time**: 4.73 seconds
- **Median execution time**: 4.48 seconds
- **Distribution**: Right-skewed, most runs 4-5 seconds
- **Outliers**: 4 instances exceeded 20 seconds (max: 67.63s)

### Emotional Evaluation Methods

#### Text-Based Analysis

1. **VADER**: Lexicon-based sentiment with intensity awareness
2. **NRC-VAD**: Valence-Arousal-Dominance lexicon mapping
3. **Transformer**: DistilBERT fine-tuned for emotion classification
4. **Text Consensus**: Majority vote across all text models

#### PAD-Based Analysis

- **Primary PAD**: Agent's emotional state at response time
- **Average PAD**: Averaged values over interaction period
- **Emotional Episodes**: Sustained affective reactions with decay

### Topic Modeling Results

LDA analysis revealed 5 distinct communication topics:

| Topic | Label                    | Key Words                                  | Mean Emotional Profile               |
| ----- | ------------------------ | ------------------------------------------ | ------------------------------------ |
| 1     | Environmental Perception | light, darkness, shadow, gloom, sense      | Low pleasure, moderate arousal       |
| 2     | Emotional Suffering      | moment, eternity, stifling, suffocating    | Very low pleasure, high arousal      |
| 3     | Hope and Longing         | warmth, sun, hope, brightness, renewal     | Moderate pleasure, low arousal       |
| 4     | Intensifying Distress    | persistent, unbearable, trapped, isolation | Very low pleasure, very high arousal |
| 5     | Existential Reflection   | existence, growth, connection, essence     | Neutral pleasure, moderate arousal   |

### Sentiment Classification Performance

Based on `comprehensive_emotion_analysis.ipynb`:

- **Model Agreement**: Text models showed varying levels of consensus
- **PAD Correlation**: Emotional agents' internal states correlated with text-derived sentiment
- **Agent-Specific Patterns**: Different agent names (Ian, Katya, Trixy, Alex, Kevin) showed distinct emotional response patterns

### Agent Comparison Findings

From `emotionality_agent_comparison.ipynb`:

- **Baseline (Kevin)**: No emotional processing, consistent responses
- **Post-appraisal (Katya)**: Emotional processing after stimulus evaluation
- **Pre-appraisal (Trixy)**: Emotional processing before stimulus evaluation
- **Combined (Alex)**: Both pre and post-appraisal processing
- **Advanced (Ian)**: Full emotional processing with memory integration

---

## Data Quality & Validation

### Dataset Structure

From `combined_data.json` (147,790 lines):

- **Interaction logs**: Complete agent responses with timestamps
- **PAD states**: Initial, before, after, and highest emotional values
- **Sensor data**: Environmental conditions during interactions
- **Flags**: Interaction triggers (wake, low light, temperature changes, etc.)
- **Performance metrics**: Runtime, call counts, tool usage
- **Internal monologue**: Agent's internal reasoning processes

### Quality Classifications

- **Good data**: Valid interactions with complete PAD and sensor information
- **Bad data**: Incomplete or corrupted interaction logs
- **Data quality flags**: Systematic quality assessment implemented

### Validation Methods

1. **Cross-model validation**: Comparing text-based and PAD-based emotion detection
2. **Temporal consistency**: Emotional state transitions over time
3. **Stimulus-response correlation**: Environmental changes vs. emotional responses
4. **Performance benchmarking**: Runtime and efficiency metrics

---

## Key Insights & Findings

### Emotional Model Effectiveness

1. **PAD model successfully captures nuanced emotional states** beyond simple positive/negative sentiment
2. **Emotional decay mechanisms** create realistic emotional dynamics
3. **Memory integration** enables emotional learning and adaptation
4. **Environmental stimuli** effectively trigger appropriate emotional responses

### Agent Architecture Insights

1. **Memory-enabled agents** (Ian) show more sophisticated responses
2. **Pre vs. post-appraisal** timing affects emotional response patterns
3. **Text vs. PAD processing** yields comparable but distinct emotional expressions
4. **Agent personality** emerges through consistent emotional patterns

### Technical Performance

1. **System operates efficiently** with sub-5-second response times
2. **MQTT protocol** handles sensor data transmission effectively
3. **LangGraph workflow** provides flexible agent behavior orchestration
4. **Vector storage** enables efficient emotional memory retrieval

### Methodological Contributions

1. **Novel PAD implementation** for plant monitoring applications
2. **Multi-modal emotion evaluation** combining text and numerical approaches
3. **Comprehensive agent comparison framework** across emotional capabilities
4. **Mathematical modeling** of emotional decay and stability

---

## Future Research Directions

### Technical Improvements

- Optimization of agent runtime performance
- Enhanced sensor integration (pH, nutrients, plant wearables)
- Real-time emotional visualization interfaces
- Extended emotional episode duration modeling

### Evaluation Enhancements

- Larger-scale human evaluation studies
- Cross-cultural emotional response validation
- Long-term emotional learning assessment
- Plant health correlation analysis

### Application Extensions

- Multi-plant monitoring systems
- Greenhouse-scale deployment
- Integration with existing agricultural IoT platforms
- Commercial plant care applications

---

## Data Files & Outputs

### Key Datasets

- `combined_data.json`: Complete interaction dataset (147K+ lines)
- Agent-specific outputs in `good_data/` and `bad_data/` directories
- Historical data archived in `past_data/`

### Configuration Files

- `agent_config.json`: Agent type definitions and parameters
- `plant.json`: Environmental thresholds and optimal conditions
- `finalized_flags.json`: Interaction trigger definitions

### Analysis Notebooks

- `comprehensive_emotion_analysis.ipynb`: Multi-method emotion evaluation
- `agent_name_stimulus_response.ipynb`: Stimulus-response pattern analysis
- `emotionality_agent_comparison.ipynb`: Agent architecture comparison
- `agent_pad_progress_over_time.ipynb`: Temporal emotional dynamics
- `distribution_and_text_vs_pad.ipynb`: Text vs. PAD correlation analysis

### Research Outputs

- Performance visualizations and statistical analyses
- Topic modeling results and emotional pattern identification
- Comparative evaluation across agent types and emotional models
- Mathematical validation of PAD implementation effectiveness

---

_This summary serves as a comprehensive reference for understanding the project's scope, methodology, findings, and potential future developments. Each section can be explored in greater detail through the corresponding thesis chapters and notebook analyses._
