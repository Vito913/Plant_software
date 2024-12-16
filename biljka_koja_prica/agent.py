from collections.abc import Callable
from typing import Annotated, TypedDict, Optional
import logging

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from agent_types import PadValues
from emodel import EmotionalModel
from chroma_manager import ChromaManager  # Import ChromaManager


class AgentStates(TypedDict):
    plant_type: str
    human_message: Optional[BaseMessage]
    messages: Annotated[list[BaseMessage], add_messages]
    emotional_model: EmotionalModel
    chroma_manager: ChromaManager  # Add chroma_manager to AgentStates


class PlantAgent:
    def __init__(
        self,
        plant_type: str,
        llm: ChatOpenAI,
        tools: list[Callable],
        emotional_model: EmotionalModel,
        chroma_manager: ChromaManager,  # Add chroma_manager to __init__
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.plant_type = plant_type
        self.tools = tools
        self.emotional_model = emotional_model
        self.chroma_manager = chroma_manager  # Initialize chroma_manager
        self.call_count = 1
        self.pad_before = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        self.app = self._create_graph()
        self.llm_with_tools = llm.bind_tools(self.tools)
        self.agent_prompt_template = self._create_prompt_template()


    def reasoner(self, state: AgentStates) -> AgentStates:
        """Core reasoning functionality"""
        self.logger.info("Performing reasoning")
        
        # Get relevant context based on the last message
        last_message = state["messages"][-1].content
        relevant_context = state["chroma_manager"].get_relevant_context(last_message)
        
        # Format context in a more readable way
        if relevant_context:
            context_parts = []
            for ctx in relevant_context:
                if 'document' in ctx:
                    context_parts.append(ctx['document'])
            context_str = "\n\n".join(context_parts)
        else:
            context_str = "No specific context available"
            
        self.logger.info(f"Retrieved {len(relevant_context)} context chunks")
        
        # Base prompt variables
        prompt_vars = {
            "plant_type": state["plant_type"],
            "messages": state["messages"],
            "emotionality": state["emotional_model"].get_pad().return_dict(),
            "current_episodes": state["emotional_model"].get_episodes() or "No current episodes",
            "relevant_context": context_str
        }
        
        # Create and invoke prompt
        finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
        messages = self.llm_with_tools.invoke(finalized_prompt)
        state["messages"].append(messages)
        return state
        
    
    def user_input(self, state: AgentStates) -> AgentStates:
        """User input processing"""
        self.logger.info("Processing user input")
        state["human_message"] = state["messages"][-1]
        return state
    
    def appraise(self, state: AgentStates) -> AgentStates:
        """Emotional appraisal if enabled"""
        self.logger.info("Performing appraisal")
        agent_input = state["messages"][-1]  # get the last two messages
        state["emotional_model"].appraise(agent_input, state["human_message"])
        return state

    def run(self, chat_history: list[BaseMessage]):
        self.logger.info("Running agent")
        state = AgentStates(
            messages=chat_history,
            plant_type=self.plant_type,
            emotional_model=self.emotional_model,
            human_message=None,
            chroma_manager=self.chroma_manager,  # Initialize chroma_manager in state
        )
        config = RunnableConfig(configurable={"thread_id": self.call_count})
        output = self.app.invoke(input=state, config=config)
        self.call_count += 1

        return output["messages"][-1]

    def _create_graph(self):

        workflow = StateGraph(AgentStates)

        workflow.add_node("reasoner", self.reasoner)
        workflow.add_node("tools", ToolNode(self.tools))
        workflow.add_node("post_appraise", self.appraise)
        workflow.add_node("user_input", self.user_input)
        
        workflow.set_entry_point("user_input")
        workflow.add_edge("user_input", "reasoner")

        workflow.add_edge("tools", "reasoner")

        workflow.add_conditional_edges("reasoner", tools_condition)
        workflow.add_edge("reasoner", "post_appraise")
        workflow.add_edge("post_appraise", END)
        return workflow.compile()


    def _create_prompt_template(self):
        # Base system message template - only include emotional episodes if they exist
        base_template = [
            ("system", """You are a sentient {plant_type}. You will be interacting with humans.
            The humans will be asking you questions about your life and experiences. 
            You can respond to the humans in any way you like.
            Keep in mind that you have emotions that you need to base your responses on. 
            To you the emotionality will be represented as vectors in the PAD (Pleasure, Arousal, Dominance) space.
            Your current emotional state is: {emotionality}
            
            Here is some relevant context about your environment:
            {relevant_context}"""),
            ("system", "Your emotional episodes: {current_episodes}"),
            MessagesPlaceholder(variable_name="messages")
        ]

        # Create template
        template = ChatPromptTemplate.from_messages(base_template)
        return template
