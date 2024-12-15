from collections.abc import Callable
from typing import Annotated, TypedDict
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


class AgentStates(TypedDict):
    plant_type: str
    messages: Annotated[list[BaseMessage], add_messages]
    emotional_model: "EmotionalModel"


class PlantAgent:
    def __init__(
        self,
        plant_type: str,
        llm: ChatOpenAI,
        tools: list[Callable],
        emotional_model: "EmotionalModel",
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.plant_type = plant_type
        self.tools = tools
        self.emotional_model = emotional_model
        self.call_count = 1
        self.pad_before = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        self.app = self._create_graph()
        self.llm_with_tools = llm.bind_tools(self.tools)
        self.agent_prompt_template = self._create_prompt_template()

    def reasoner(self, state: AgentStates) -> AgentStates:
        """Core reasoning functionality"""
        self.logger.info("Performing reasoning")
        prompt_vars = {
            "plant_type": state["plant_type"],
            "messages": state["messages"],
        }

        if "emotional_model" in state and "pad_before" in state:
            pad_values: PadValues = state["emotional_model"].get_pad()
            prompt_vars.update(
                {
                    "emotionality": [
                        pad_values.pleasure,
                        pad_values.arousal,
                        pad_values.dominance,
                    ],
                    "current_episodes": state["emotional_model"].get_episodes(),
                }
            )

        finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
        messages = self.llm_with_tools.invoke(finalized_prompt)
        state["messages"].append(messages)

        return state

    def appraise(self, state: AgentStates) -> AgentStates:
        """Emotional appraisal if enabled"""
        self.logger.info("Performing appraisal")
        input_text = state["messages"][-1].content
        state["emotional_model"].appraise(str(input_text))
        return state


    def run(self,chat_history: list[BaseMessage]):
        self.logger.info("Running agent")
        
        state = AgentStates(messages=chat_history, plant_type=self.plant_type, emotional_model=self.emotional_model)
        config = RunnableConfig(
            configurable={"thread_id": self.call_count}
        )
        output = self.app.invoke(input=state, config=config)
        self.call_count += 1
        
        return output["messages"][-1]
        
    def _create_graph(self):
        workflow = StateGraph(AgentStates)

        workflow.add_node("reasoner", self.reasoner)
        workflow.add_node("tools", ToolNode(self.tools))
        workflow.add_node("post_appraise", self.appraise)
        workflow.add_node("pre_appraise", self.appraise)

        workflow.set_entry_point("pre_appraise")

        workflow.add_edge("tools", "reasoner")
        workflow.add_edge("pre_appraise", "reasoner")
        workflow.add_conditional_edges("reasoner", tools_condition)
        workflow.add_edge("reasoner", "post_appraise")
        workflow.add_edge("post_appraise", END)
        return workflow.compile()

    def _create_prompt_template(self):
        system_message = """You are a sentient {plant_type}. You will be interacting with humans.
        The humans will be asking you questions about your life and experiences. 
        You can respond to the humans in any way you like. 
        Keep in mind that you have emotions that you need to base your responses on. 
        To you the emotionality will be represented as vectors in the PAD (Pleasure, Arousal, Dominance) space.
        Your current emotional state is {emotionality}.
        Also your current mood is based on this episode: {current_episodes}."""
        return ChatPromptTemplate(
            [
                SystemMessage(system_message),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )
