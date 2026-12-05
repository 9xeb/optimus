# Reimplementation of a dspy.ReAct because the new one in 3.5.0:
# 1. is structurally unfeasible for smaller models
# 2. hard to streamify
# 3. kind of broke everything nice thing I had built around the previous one

# All the good stuff moved here: full control over dynamic information between steps, tool discovery, soft recoveries (no agent restarts)

import json
import dspy
import inspect
from dspy.utils.exceptions import AdapterParseError
from dataclasses import dataclass, asdict, fields
from src.utils import State, ToolCall, update_action_metrics, require_approval, Task, CompactTool
from src.log import log_internal_event, log_error

class OAgent(dspy.Module):
    """
    Optimus-native agent, similar to Old-style (3.4) ReAct loop, but with full control.
    
    Current implementation runs a two-step agentic loop: 
        1. Choose the next tool calls for `task`
        2. Roll memory canvas (a string) from outputs of tool calls for `task`
    The two-steps variant adds self-compacting, self-correcting and self-organizing focus to what would otherwise be a typical agentic loop.
    Step two can be seen as a less clunky evolution of context segmentation. Can still go much further even with smaller models.
    """
    def __init__(self, state: State, tools: list[dspy.Tool], dataset: list = None, memory: list = None, discovery: bool = True, max_iters: int = 100):
        self.max_iters = max_iters
        self.state = state
        self.discovery = discovery
        if discovery:
            # self.tools = []
            self.metatools = [
                # dspy.Tool(self.clear_knowledge),
                # dspy.Tool(self.expand_output),
                dspy.Tool(self.describe_tools),
                dspy.Tool(self.escalate),
                dspy.Tool(self.finish)
            ] + [
                # dspy.Tool(
                CompactTool(
                    tool.func,
                    name=tool.name,
                    # desc=f"Refer to `describe_tools` to access the full description of `{tool.name}`",
                    args=tool.args,
                    arg_types=tool.arg_types,
                    # arg_desc={"args": f"Refer to `describe_tools` to access the full description of `{tool.name}`"}
                )
                # dspy.Tool(tool.func, desc=f"Refer to `describe_tools` to access the full description of `{tool.name}`")
                for tool in tools
            ]
        else:
            # self.tools = tools
            self.metatools = tools + [dspy.Tool(self.escalate), dspy.Tool(self.finish)]

        self.memory_tools = [
            dspy.Tool(self.get_memory),
            dspy.Tool(self.add_memory),
            dspy.Tool(self.amend_memory),
            dspy.Tool(self.delete_memory),
            dspy.Tool(self.finish)
        ]

        self.discovered_tools = []
        self.trajectory = None
        self.memory_update_due = False
        self.memory = memory if memory else []                    # experimental memory canvas
        self.dataset = dataset if dataset is not None else []   # this is a reference to the outside object if present
        self.trajectory_cursor = 0

        # This signature leverages as much native chat template parts as possible
        class ActionSignature(dspy.Signature):
            """Chain as many next steps as possible at once to perform the task."""

            # Main input fields: list of (native) tools and discoverable (non-native) extra tools, native tool call history and task at hand
            tools: list[dspy.Tool] = dspy.InputField()                                  # native tool specs
            task: dict = dspy.InputField()
            # trajectory: dspy.History = dspy.InputField()                                # native tool call history
            memory: list = dspy.InputField()
            # extra_tools: list[dict] = dspy.InputField()                                 # free form tools
            # working_memory: str = dspy.InputField()                                     # experimental memory canvas

            # Main output fields: reasoning and the next tool calls
            reasoning: dspy.Reasoning = dspy.OutputField()  # native reasoning
            next_tool_calls: dspy.ToolCalls = dspy.OutputField()                        # native tool calls

            # Piggyback useful control metadata (this breaks tool call grammar)
            goal: str = dspy.OutputField(desc="What the next_tool_calls are meant to achieve.")
            risky: bool = dspy.OutputField(desc="True if the next_tool_calls are potentially destructive. False otherwise.")
        self.action_signature = ActionSignature
        self.act = dspy.Predict(self.action_signature)

    async def aforward(self, task: Task, extra_dataset: list, **kwargs):
        """Agent loop"""
        output = dspy.Prediction(final_answer="Agent did not run", dataset=self.dataset, memory=self.memory)
        self.discovered_tools = []    # clear list of discovered tools
        self.trajectory = dspy.History(messages=[])
        self.trajectory_cursor = 0

        # Present previous agent outputs as tool calls
        self.discovered_tools = []
        remaining_iters = self.max_iters
        # tool_error = False
        self.memory_update_due = False
        self.trajectory = dspy.History(messages=extra_dataset + self.dataset)

        log_internal_event(f"[OAgent] Available tools: {json.dumps([tool.name for tool in self.metatools], indent=4)}")
        old_prompt = ""
        while remaining_iters > 0:
            remaining_iters -= 1
            log_internal_event(f"[OAgent] Task is ({task.title}) ({task.task})")

            previous_dataset_size = len(self.dataset)
            # 0. Update trajectory buffer in standard dspy.History format (leverages native model chat templates that they were trained on)
            # self.trajectory.messages.append(
            log_internal_event(f"[OAgent] Updating trajectory buffer")
            # log_internal_event(f"[OAgent] Trajectory buffer size is {len(self.trajectory.messages)}")
            log_internal_event(f"[OAgent] Dataset is {json.dumps(self.dataset, indent=4)}")
            log_internal_event(f"[OAgent] Discovered tools are: {self.discovered_tools}")

            if self.state.paused:
                log_internal_event(f"[OAgent] Agent paused by user.")
                await self.state.control_event.wait()   # wait for signal that clears pause

            # 3. Generate new tool calls from tool calls buffer and memory canvas
            self.trajectory = dspy.History(messages=extra_dataset + self.dataset)
            try:
                action = await self.act.acall(
                    tools=self.metatools,
                    # tools=[tool if tool.name in ["describe_tools", "escalate", "finish"] else tool.name for tool in self.metatools],
                    # trajectory=self.trajectory,
                    memory=[
                        {
                            "input": item["input"],
                            # output rendering logic
                            "output": item["output"]
                            # "output": (
                            #     json.dumps(item["output"])[:item["visible"]] if item.get("visible") else json.dumps(item["output"])
                            # ) + (
                            #     " ... (use `expand_output` for more)" if item.get("visible") and item["visible"] < len(json.dumps(item["output"])) else ""
                            # )
                        }
                        for item in extra_dataset + self.dataset
                    ],
                    task={
                        # "memory": self.memory,
                        "task": task.title,                 # this never changes, anchors the problem even after repeated self-learning steps
                        # "suggestions": task.task,
                    }
                )
            except AdapterParseError as e:
                log_error(f"[OAgent] Error: {e.__cause__}")
                self.dataset += [
                    {"input": "common_tool_call_mistake", "output": str(e.__cause__)}
                ]
                # self.memory += [
                #     {"tool_call_error": str(e.__cause__)}
                # ]
                continue

            # log_error(f"LM supports function calling: {self.state.lm.supports_function_calling}")
            if len(self.state.lm.history) > 0:
                log_error(f"DEBUG: {json.dumps(self.state.lm.history[-1]["messages"], indent=4)}")
                def first_difference(s1, s2):
                    for i, (a, b) in enumerate(zip(s1, s2)):
                        if a != b:
                            return i

                    if len(s1) != len(s2):
                        return min(len(s1), len(s2))

                    return None
                new_prompt = json.dumps(self.state.lm.history[-1]["messages"])
                log_error(f"(old_prompt: {len(old_prompt)}) (new_prompt {len(new_prompt)}) (difference at {first_difference(old_prompt, new_prompt)}): {old_prompt[:first_difference(old_prompt, new_prompt)]}")
                old_prompt = new_prompt


            if action.next_tool_calls is None:
                action.next_tool_calls = dspy.ToolCalls(tool_calls=[])
            if len(action.next_tool_calls.tool_calls) == 0:
                return dspy.Prediction(final_answer=action.reasoning.content, dataset=self.dataset)
            if self.state.paused:
                log_internal_event("[OAgent] Agent paused by user.")
                await self.state.control_event.wait()   # wait for signal that clears pause

            if previous_dataset_size != len(self.dataset):
                # Historical dataset has changed, repeat agent step
                log_internal_event(f"[OAgent] Detected external change in dataset for [{task.title}]. Letting agent know.")
                continue

            # 5. Run tools, collect results and update dataset
            # self.dataset += await self.run_tools(
            new_dataset_entries, final_answer = await self.run_tools(
                action=action
            )
            if len(new_dataset_entries) > 0:
                self.dataset += new_dataset_entries

            # Catch final answer
            if final_answer:
                output = dspy.Prediction(
                    final_answer=final_answer,
                    dataset=self.dataset,
                    memory=self.memory
                )
                break

            # # Update native trajectory
            # self.trajectory = dspy.History(messages=extra_dataset + self.dataset)
            # # Update memory canvas
            # finished = False
            # # memory_snapshot = [entry for entry in self.memory]        # Create a snapshot of the memory
            # while not finished:
            #     try:
            #         log_internal_event(f"[OAgent Memory] Trajectory size is {len(self.trajectory.messages)}")
            #         memory = await self.act.acall(
            #             tools=self.memory_tools,
            #             trajectory=self.trajectory,
            #             task={
            #                 # "task": "Transfer knowledge from previous tool calls to memory",      # this never changes, anchors the problem even after repeated self-learning steps
            #                 # "memory_to_update": self.memory,
            #                 "task": "Align the memory with the current context."      # this never changes, anchors the problem even after repeated self-learning steps
            #                 # "task": "Update memory based on the current context."      # this never changes, anchors the problem even after repeated self-learning steps
            #             }
            #         )
            #         entries, finished = await self.run_tools(action=memory)
            #         log_error(f"[OAgent Memory] Entries: {entries}")
            #         if len(entries) > 0:
            #             self.dataset += entries
            #     except AdapterParseError as e:
            #         log_error(f"[OAgent] Error: {e.__cause__}")
            #         self.dataset += [
            #             {"question": e.__cause__}
            #         ]
            #         continue
            #     # finished = True
            # # self.dataset = []   # reset dataset

        # 7. Signal agent budget exhaustion or error
        if remaining_iters == 0:
            output = dspy.Prediction(
                final_answer=f"Execution ran out of budget (max {self.max_iters} steps). The step you provided may have been too complex.",
                dataset=self.dataset,
                memory=self.memory,
                # failure=True
            )
        # else:
        #     output = dspy.Prediction(final_answer="", dataset=[], failure=True)
        return output

    async def run_tools(self, action: dspy.Prediction):
        """
        Run tools as declared in the agent action.
        Return tool calls and results in dspy.History format, plus an error flag and updated tool count.
        """
        # if action.next_tool_calls is not None:
        #     log_internal_event(f"[TOOLS] {json.dumps([{"name": call.name, "args": call.args} for call in action.next_tool_calls.tool_calls], indent=4)}")
        # else:
        #     log_internal_event(f"[TOOLS] None.")
        # for call in action.next_tool_calls:
        tool_calls = []
        # tool_call_results = []
        tool_error = False
        self.state.tasks[self.state.current.title]["trajectory"] += [action.goal]
        for call in (action.next_tool_calls.tool_calls if action.next_tool_calls else []):
            # try:
            # Find matching tool
            tool_output = None
            for tool in self.metatools + self.memory_tools:
                if tool.name == call.name:
                    # call the tool if found
                    try:
                        # tool_count += 1
                        log_internal_event(f"[OAgent] Calling tool [{call.name}] (risky: {action.risky})")
                        if not action.risky:
                            tool_output = await tool.acall(**call.args)
                        else:
                            gated_tool = dspy.Tool(
                                require_approval(self.state, tool=tool, goal=action.goal),
                                name=tool.name,
                                desc=tool.desc,
                                args=tool.args,
                                arg_types=tool.arg_types
                            )
                            tool_output = await gated_tool.acall(**call.args)
                    except* Exception as eg:
                        log_error(f"[OAgent] Tool error: {eg.exceptions}")
                        tool_output = str(eg.exceptions)
                        tool_error = True
                        self.memory_update_due = False
            if tool_output is None:
                log_error(f"[OAgent] Tool [{call.name}] not found, letting agent observe the mistake.")
                tool_output = f"Tool `{call.name}` does not exist."
                tool_error = True
            # Intercept finish and stop there
            if call.name == "finish":
                log_internal_event(f"[OAgent] Caught final answer: [{tool_output}]")
                return [], tool_output
            # Update dataset in native history compatible format
            self.trajectory_cursor += 1
            tool_calls += [
                {
                    # "id": str(self.trajectory_cursor),
                    # "call_id": str(self.trajectory_cursor),
                    "id": json.dumps({"goal": action.goal, "name": call.name, "args": call.args}),
                    "call_id": json.dumps({"goal": action.goal, "name": call.name, "args": call.args}),
                    "name": call.name,
                    "args": call.args,
                    "value": tool_output,
                    "is_error": False
                }
            ]
            self.memory_update_due = True
            # else:
            #     log_internal_event(f"[OAgent] Did not register [{call.name}] in tool call buffer for better efficiency.")
            # self.discovered_tools += [call.name]        # this implicitly discovers when called without previous discovery (blind call)
            log_internal_event(f"[OAgent] Caught tool output: {tool_output[:50]} ... (more output)")
            # except AdapterParseError as e:
            #     log_error(f"[OAgent] Error: {e.__cause__}")
            #     self.trajectory_cursor += 1
            #     tool_calls += [
            #         {
            #             # "id": self.trajectory_cursor,
            #             # "call_id": self.trajectory_cursor,
            #             "id": json.dumps({"goal": action.goal, "name": call.name, "args": call.args}),
            #             "call_id": json.dumps({"goal": action.goal, "name": call.name, "args": call.args}),
            #             "name": call.name,
            #             "args": call.args,
            #             "value": str(e.__cause__),
            #             "is_error": True
            #         }
            #     ]
                # Let LLM see call syntax mistakes
                # e.__cause__     # which shape failed
                # e.lm_response   # full raw response
                # e.parsed_result #fields that DID parse
        # return [
        #     {
        #         "tool_calls": {
        #             "tool_calls": tool_calls,
        #             "tool_call_results": tool_calls
        #         }
        #     }
        # ], None
        return [
            # {"name": call.name, "args": call.args, "value": call.value}
            # {"question": action.goal, "answer": call["value"]}
            {
                "input": action.goal,
                "output": call["value"],
            } 
            | ({"persistent": "true"} if call["name"] == "escalate" else {})                            # only escalation persists across agents
            | ({"visible": min(len(call["value"]), 50)} if call["name"] != "expand_output" else {})    # output expansion report is never trimmed
            for call in tool_calls
        ], None

    async def expand_output(self, input_name: str):
        """
        See more output of an input (50 more characters)
        
        Args:
            input_name: the content of the `input` field of the item in memory that you want to expand the output of.
        """
        if not any([item["input"] == input_name for item in self.dataset]):
            return f"Input [{input_name}] does not exist in memory."
        for item in self.dataset:
            if item["input"] == input_name:
                if not item.get("visible") or item["visible"] == len(item["output"]):
                    return f"Output of input [{input_name}] is already fully expanded."
                else:
                    item["visible"] = min(len(item["output"]), item["visible"]+50)
                    return f"Output of input [{input_name}] was expanded by 50 characters."
        # self.dataset = [
        #     item if item["input"] != "input" else item | {"visible": min(len(item["output"], item["visible"]+50))}
        #     for item in self.dataset
        # ]

    async def update_knowledge(self, task: Task, tool_error: bool):
        """
        Roll a new version of the knowledge and return it.
        """
        # Discovery updates the tool signatures at the next agent iteration
        # If not only discovery then it's worth rolling the memory
        # if any([tool_call["name"] != "describe_tools" for tool_call in tool_calls]) and not tool_error:
        if not tool_error and self.memory_update_due:
            log_internal_event(f"[OAgent] Updating memory canvas (trajectory_changed: {self.memory_update_due}) (tool_error: {tool_error}).")
            self.state.tasks[task.title]["state"] = "learning"    # flag task as learning
            pred = await self.roll.acall(
                # trajectory=dspy.History(messages=latest_tool_calls), # this gives error if an empty list of toll calls is provided
                trajectory=self.trajectory, # this gives error if an empty list of toll calls is provided
                working_memory=self.memory,
                task={
                    "task": task.title,                 # this never changes, anchors the problem even after repeated self-learning steps
                    "suggestions": task.task
                },
            )
            self.state.tasks[task.title]["state"] = "awake"       # restore task state
            self.memory_update_due = False
            return pred.new_working_memory
        else:
            log_internal_event(f"[OAgent] Skipping memory canvas update (trajectory_changed: {self.memory_update_due}) (tool_error: {tool_error}).")
            self.memory_update_due = False
            return self.memory

    # async def finish(self, final_answer: str, open_points: list, failure: bool):
    async def finish(self, final_answer: str):
        """
        Call this when the task is complete.

        Args:
            final_answer: the final answer to the task.
        """
            # anomalies: list of anomalies, if any, happened during tool calls.
            # tooltips: transferable lessons based on this experience, if any, to get fewer tool errors.
            # tooltips: transferable lessons based on this experience, if any, to better use the available tools next time you are presented with similar tasks
            # lessons: transferable lessons, if any, to do better next time you are presented with similar tasks
            # lessons: a list of strings, containing any new thing that you learned about the environment.
        # Call this tool when you have exhausted all possible options to complete the task.
        # some tips to avoid repeating mistakes from in this run, in future iterations of this task.
        # if anomalies is not None:
        #     log_internal_event("[OAgent] Updating dataset")
        #     self.dataset += anomalies
        #     # log_internal_event("[OAgent] Dataset updated")
        return final_answer

    async def describe_tools(self, names: list[str]):
        """Get full descriptions of some extra_tools, by tool name."""
        update_action_metrics(state=self.state, action_count=1)
        available_tool_names = [tool.name for tool in self.metatools]
        matches = [
            {"name": tool.name, "desc": tool.desc, "args": tool.args}
            for tool in self.metatools
            if tool.name in names
        ]
        log_internal_event(f"[OAgent] Discovered tools: {names}")
        # await self.state.actions.put({"task": self.state.current.title, "data": "Describing tools..."})
        self.discovered_tools += names
        return matches if len(matches) > 0 else f"No tools named: {names} found. Descriptions are available for the following tool names: {[tool.name for tool in self.metatools]}"

    async def escalate(self, question: str):
        """
        Escalate to the user with clear reasons, when faced with blocking issues and unable to complete the task.
        It is forbidden to ask the user to solve the task for you.
        """
        update_action_metrics(state=self.state, action_count=1)
        # Escalate to the user for guidance when unable to fully complete the task.
        try:
            answers = []
            # questions = [question]
            # for question in questions:
            # Trigger situation, await for user response
            self.state.situation = {"type": "question", "parent": self.state.current.title, "question": question}
            log_internal_event(f"[SITUATION] {json.dumps(self.state.situation, indent=4)}")
            await self.state.situation_event.wait()
            self.state.situation = {}      # clear situation so backend knows
            answer = self.state.resolution
            self.state.situation_event.clear()
            # Update local dataset
            # self.dataset += [
            #     {
            #         "question": question,
            #         "answer": answer
            #     }
            # ]
            # self.memory_update_due = True
            # answers += [{"question": question, "answer": answer}]
        except Exception as e:
            log_error(f"User error: {e}")
            self.state.error = f"User escalation is failing, this is most likely a bug: {e}"
            raise e
        # return answers
        return answer

    async def get_memory(self):
        """Get the current state of the memory"""
        return json.dumps(self.memory)
    async def add_memory(self, memory: str):
        """Add a memory when new information is available."""
        entry = {"idx": len(self.memory), "memory": memory}
        if memory not in [item["memory"] for item in self.memory]:
            self.memory += [entry]
        else:
            log_internal_event(f"[OAgent Memory] Memory [{memory}] already present, skipping addition.")
        return f"Added memory: {entry}"
    async def delete_memory(self, idx: str):
        """Delete a memory by idx, when the information contained in it is proven to be false."""
        self.memory = [
            entry
            for entry in self.memory
            if entry["idx"] != idx
        ]
        return f"Deleted memory with id: {idx}"
    async def amend_memory(self, idx: int, memory: str):
        """Amend a memory by idx, to reuse an existing piece of memory with some changes"""
        amended_entry = {"idx": idx, "memory": memory}
        self.memory = [
            entry if entry["idx"] != idx else amended_entry
            for entry in self.memory
        ]
        return f"Amended memory: {amended_entry}"