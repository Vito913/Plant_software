# To-Do list and time for completion

- [x] Create a timeline for the project

## Code for the project

### Frontend

- [ ] Creating a frontend using streamlit
  - [x] Adding a way to download data for specific agent
  - [x] Adding a way to download sensor data
  - [x] Adding a way to send messages to specific agent
  - [ ] Adding a way to see the chat history
- [x] Creating API for the frontend
  - [x] Adding a way to download data for specific agent
  - [x] Adding a way to download sensor data
  - [x] Adding a way to send messages to specific agent
  - [x] Adding a way to see the chat history

- [ ] Finish the frontend problems consisting of the following ~3h:
  - [ ] Fix the problem where data wont download for specific model - 1 hour
  - [ ] Fix the problem where sending messages to specific models doesn't work - 1 hour
  - [ ] Adding a better way of selecting the agent - 1 hour
- [ ] Testing all of the functions created - not needed as we are winging it

### Databases

- [x] Mysql:
  - [x] Creating database and tables
  - [x] Creating functions to interact with the database
    - [x] Saving chat history
      - [x] Simple model save chat
      - [x] Complex model save chat
    - [x] Getting sensor information:
      - [x] Getting sensor information for a specific sensor
      - [x] Getting average sensor information for a specific sensor
      - [x] Getting all sensor data
      - [x] Checking if someone moved the plant
      - [x] Checking light quality readings
  - [x] Testing all of the functions created
- [x] Chromadb:
  - [x] Creating storage for conversations
    - [x] Saving summary of conversation
    - [x] Saving summary of conversation with emotions
  - [x] Getting information from storage
    - [x] Getting information using current emotionality only
    - [x] Getting information using current text only
    - [x] Getting information using current text and emotionality
  - [x] Testing all of the functions created

### MQTT

- [x] Implementation of mosquitto mqtt broker
- [x] Implementation of mqtt client
  - [x] Implementation of mqtt client for sending messages
  - [x] Implementation of mqtt client for receiving messages
- [x] Implementation of a way to store message to database
- [x] Testing all of the functions created

### Docker

- [x] Implementation of dockerfile for the agent run
- [x] Implementation of dockerfile for the frontend
- [x] Docker-compose file for running the agent and frontend together along with the databases and mqtt

### Agent

- [x] Custom agent creation
  - [x] Added a way to create multiple agents with different configurations
  - [x] Added different state configurations
  - [x] Added different agent states based on the configuration
  - [x] Added different tools based on the configuration
  - [x] Added different memory based on the configuration
  - [x] Different emotional states based on the configuration

#### Agent tools

- [x] Implementation of tools for different agent
  - [x] Created class that generates tools for agent as some of the tools need certain things to be initialized first
  - [x] Implementation of tool for memory
    - [x] Memory using current emotionality
    - [x] Memory using current text
    - [x] Memory using current text and emotionality
    - [x] Memory using recent interactions
  - [x] Implementation for tool that looks up sensor information
  - [x] Implementation of tool that checks time
  - [x] Implementation of tool that returns detailed emotion information

#### Agent Emotionality

- [ ] Created class that keeps track of the emotionality for the agent
  - [x] Added a way to update the emotionality
  - [x] Added a way to get the emotionality
  - [x] Added a way to update emotionality with decay
  - [x] Added emotional episodes and something to keep track of them
  - [x] Added a way to update the emotionality based on the emotional episodes
  - [x] Added appraisal
  - [x] Added functions that convert from Ekman to PAD
  - [x] Added functions that maps PAD to emotions
  - [ ] Implementing and testing functions that convert from PAD to emotions - 20 minutes

### PlantMonitoring

- [x] Implementation of flagger:
  - [x] Check immediate conditions
  - [x] Check trends over 5 minutes
  - [x] Check trends over 1h
- [x] Implementation of PlantMonitoring
  - [x] Creating threads for each agent running
  - [x] Process data for agent
    - [x] Processing data for simplest agent
    - [x] Processing data for agent with text instead of raw sensor data
    - [x] Processing data for complex agent
    - [x] Running the agent and getting the output
- [x] Implementing plant system manager (Used for running and interacting with multiple agents)
  - [x] Get information about the agent
  - [x] Add new agent
  - [x] Remove agent
  - [x] Stop / Start all agents
  - [x] Return agent
- [ ] Testing all of the functions created - we are winging this one and trusting that everything works

### Misc

- [x] Added logging to each of the components
- [x] Added error handling to each of the components with custom exceptions
- [x] Added a way to run the system with a single command
- [ ] Fake data generation for testing purposes - 2 hours
- [ ] Added documentation for each of the components - 15 minutes as can be generated with ai and then edited
- [ ] Added multiple agents running at the same time
  - [ ] Testing multiple agents running at the same time - 15 minutes if works else 2 hours
- [ ] Added tests for each of the components - Not needed as we are winging it

### Experimentation

- [ ] Finalizing Experiments - 4 hours
  - [x] Implementation of simplest agent
  - [x] Implementation of agent with text instead of raw sensor data
  - [x] Implementation of agent with pad (As vector) and appraisal on input
  - [x] Implementation of agent with pad (As vector) and appraisal on output
  - [x] Implementation of agent with pad (As vector) and appraisal on input and output
  - [x] Implementation of agent with pad (As vector) and emotional episodes and memory
  - [ ] Implementation of agent with pad (As vector) and emotional episodes - 30 minutes
  - [ ] Implementation of agent with pad converted to emotions (Feature is done but needs to be tested) - 30 minutes
  - [ ] creating configurations for agents with new emotionality model - 3 hours
  - [ ] Using different language models - 15 minutes

- [ ] Running Experiments - 1 day
- [ ] Analyzing Experiments - 4h
  - [ ] Processing the data - 30 minutes
  - [ ] Implementing emotion analysis - 5 hour
    - [ ] Implementing text analysis - 1-2 hour
    - [ ] Implementing different emotionality analysis - 1-2 hour

## Writing latex

- [ ] Writing latex code for the thesis - a while
  - [ ] Abstract - 1 hour
  - [x] Introduction
  - [ ] Literature review - 3 hours
    - [ ] Looking over what was written, seeing what is relevant and what is not - 1 hour
    - [ ] Rewriting the literature review - 2 hours
  - [ ] Methodology - ~8 hours
    - [ ] Mentioning the plant used - 20 minutes
    - [x] Going into depth about the technology used
      - [x] Mentioning the sensors used
      - [ ] Going over information storage - 2 hours
    - [ ] Going into depth about different agents - 2 hours
    - [ ] Going into depth about the emotionality - 2 hours
    - [ ] Going over language models - 2 hours
  - [ ] Results - ??
    - [ ] Going over the results for each of the agents - ??
    - [ ] Comparing the results to what was expected - ??
    - [ ] Going over the results for the emotionality - ??
    - [ ] Going over the results for the language models - ??

  - [ ] Discussion - 4 hours
    - [ ] Discussing the results - 1 hour
    - [ ] Discussing the emotionality and possible improvements - 3 hours
    - [ ] Discussing the language models and possible improvements - 1 hour
    - [ ] Discussing impact of different agents - 2 hours
  - [ ] Conclusion - 3 hour
  - [ ] Future work - 1 hour
  - [x] References
  - [ ] Appendices - 2 hours
    - [ ] Adding code to the appendices - 30 minutes
    - [ ] Adding the data to the appendices - 30 minutes
