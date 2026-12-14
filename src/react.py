# Reimplementation of a dspy.ReAct because the new one in 3.5.0:
# 1. is structurally unfeasible for smaller models
# 2. hard to streamify
# 3. kind of broke everything nice thing I had built around the previous one

# All the good stuff moved here: full control over dynamic information between steps, tool discovery, soft recoveries (no agent restarts)

import json
import datetime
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
    # def __init__(self, state: State, tools: list[dspy.Tool], working_memory: list = None, discovery: bool = True, max_iters: int = 100):
    def __init__(self, state: State, tools: list[dspy.Tool], discovery: bool = True, escalation: bool = False, max_iters: int = 20):
        self.max_iters = max_iters
        self.state = state
        self.discovery = discovery
        self.metatools = []
        if discovery:
            # self.tools = []
            self.metatools = [
                CompactTool(
                    tool.func,
                    name=tool.name,
                    args=tool.args,
                    arg_types=tool.arg_types,
                )
                for tool in tools
            ] + [
                # dspy.Tool(self.access_memory),
                dspy.Tool(self.describe_tools),
                dspy.Tool(self.finish)
            ]
        else:
            # self.tools = tools
            self.metatools = tools + [dspy.Tool(self.finish)]
        if escalation:
            self.metatools.append(dspy.Tool(self.escalate))

        # Keep original tools as reference when describing
        self.external_tools = tools

        self.memory_tools = [
            # dspy.Tool(self.get_memory),
            # dspy.Tool(self.add_memory),
            # dspy.Tool(self.amend_memory),
            # dspy.Tool(self.delete_memory),
            # dspy.Tool(self.finish)
        ]

        self.discovered_tools = []
        # self.trajectory = None
        # self.memory_update_due = False
        # self.memory = memory if memory else []                    # experimental memory canvas

        # # Reference received list to detect changes from outside
        # self.working_memory = working_memory if working_memory is not None else []
        self.working_memory = []

        # if working_memory:
        #     # Create a copy of the received memory
        #     self.working_memory = [item for item in working_memory]
        # else:
        #     self.working_memory = []
        # self.trajectory_cursor = 0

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

    async def aforward(self, task: Task, working_memory: list, **kwargs):
        """Agent loop"""
        # TODO: hide all last outputs to preseve memory and add append a `hide` episodic memory in working memory, so agent can `un-hide` if it needs
        # TODO: if this works, it becomes a rolling context segmentation (single agent)

        self.working_memory = working_memory
        output = dspy.Prediction(report="Agent did not run", working_memory=self.working_memory)
        self.discovered_tools = []    # clear list of discovered tools
        # self.trajectory = dspy.History(messages=[])
        # self.trajectory_cursor = 0

        # Present previous agent outputs as tool calls
        self.discovered_tools = []
        remaining_iters = self.max_iters
        # tool_error = False
        # self.memory_update_due = False
        # self.trajectory = dspy.History(messages=episodic_memory + self.working_memory)

        log_internal_event(f"[OAgent] Available tools: {json.dumps([tool.name for tool in self.metatools], indent=4)}")
        old_prompt = ""
        max_prompt_size = len(old_prompt)
        while remaining_iters > 0:
            remaining_iters -= 1
            log_internal_event(f"[OAgent] Task is ({task.title}) ({task.task})")

            previous_working_memory_size = len(self.working_memory)
            # 0. Update trajectory buffer in standard dspy.History format (leverages native model chat templates that they were trained on)
            # self.trajectory.messages.append(
            log_internal_event(f"[OAgent] Updating trajectory buffer")
            # log_internal_event(f"[OAgent] Trajectory buffer size is {len(self.trajectory.messages)}")
            # log_internal_event(f"[OAgent] Working memory is {json.dumps(self.working_memory, indent=4)}")
            log_internal_event(f"[OAgent] Discovered tools are: {self.discovered_tools}")
            # log_internal_event(f"[OAgent] (unhidden) Working memory is {json.dumps([item for item in self.working_memory if not item.get("hidden")], indent=4)}")

            if self.state.paused:
                log_internal_event(f"[OAgent] Agent paused by user.")
                await self.state.control_event.wait()   # wait for signal that clears pause

            # 3. Generate new tool calls from tool calls buffer and memory canvas
            # self.trajectory = dspy.History(messages=episodic_memory + self.working_memory)
            try:
                # TODO: implement a two way step first expand memory items by ID, then run tools
                # if this works, we get rolling context segmentation (one agent) - context grows even slower and selectively, in segments
                # like shopping from a growing shelf of compressed memories, expanded on request


                # if len([item for item in self.working_memory if not item.get("procedural")]) > 1 and not self.working_memory[-1].get("procedural"):
                #     # Hide all but the last output
                #     for item in self.working_memory[:-1]:
                #         item["hidden"] = "True"

                #     # Un-hide using agent
                #     _ = await self.act.acall(
                #         tools=[dspy.Tool(self.access_memory)],
                #         memory=[
                #             {
                #                 "index": idx,
                #                 "timestamp": item.get("timestamp"),
                #                 "input": item["input"],
                #                 "output": "If you need this, call `expand_memory` and include this index." if item.get("hidden") else item["output"]
                #             }
                #             for idx, item in enumerate(self.working_memory[:-1])
                #             if not item.get("procedural")
                #         ] + [
                #             # last memory piece is always visible
                #             {
                #                 "timestamp": self.working_memory[-1]["timestamp"],
                #                 "input": self.working_memory[-1]["input"],
                #                 "output": self.working_memory[-1]["output"] # last memory is always visible
                #             }
                #         ],
                #         task={
                #             "task": task.title
                #         }
                #     )

                # TODO: try just adding the access_memory tool to the main agent, hide all but procedural and last item as usual
                # # Hide all but the last output
                # for item in self.working_memory[:-1]:
                #     if not item.get("procedural"):
                #         item["hidden"] = "True"

                # TODO: make the memory mask dynamic, directed by the LLM
                masked_working_memory = [
                    # This is the presentation layer, here we decide how agents see each memory piece
                    {
                        "idx": idx,
                        "timestamp": item.get("timestamp"),
                        "input": item.get("input"),
                        # "content": "Accessible via the `access_memory` tool." if not item.get("procedural") else item["output"]
                        "output": item["output"]
                        # "content": item["output"] if not item.get("hidden") or item.get("procedural") else "Accessible via the `access_memory` tool."
                        # "input": item["input"],
                        # "output": item["output"]
                        # "output": item["output"] if not item.get("hidden") or item.get("procedural") else "Include this in `access_memory` if you need."
                    }
                    for idx, item in enumerate(self.working_memory)
                    # apply memory mask
                    if (
                        # all memories of this task since the start of this task
                        item["task"] == task.task
                        and datetime.datetime.fromisoformat(task.timestamp) <= datetime.datetime.fromisoformat(item["timestamp"])
                    ) or (
                        # all the reports
                        item["source"] == "agent"
                        and (
                            # between the start of the root task and right now
                            datetime.datetime.fromisoformat(self.state.root.timestamp)
                            <= datetime.datetime.fromisoformat(item["timestamp"])
                            <= datetime.datetime.now(datetime.UTC)
                        )
                    ) or item.get("procedural") # all procedural memories
                ]
                log_internal_event(f"[OAgent] (unhidden, masked) Working memory is {json.dumps([item for item in masked_working_memory if not item.get("hidden")], indent=4)}")

                action = await self.act.acall(
                    tools=self.metatools,
                    # trajectory=self.trajectory,
                    memory=masked_working_memory,
                    task={
                        "task": task.title,                 # this never changes, anchors the problem even after repeated self-learning steps
                        "amendments": [
                            item["output"]
                            for item in self.working_memory
                            if item.get("source") == "user" and item["task"] == task.title
                        ]
                        # "suggestions": task.task,
                    }
                )
            except AdapterParseError as e:
                log_error(f"[OAgent] Error: {e.__cause__}")
                self.working_memory += [
                    {
                        "task": self.state.current.title,
                        "source": "self",
                        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                        "input": "common_tool_call_mistake",
                        "output": str(e.__cause__), "procedural": False
                    }
                ]

                # self.memory += [
                #     {"tool_call_error": str(e.__cause__)}
                # ]
                # Let LLM see call syntax mistakes
                # e.__cause__     # which shape failed
                # e.lm_response   # full raw response
                # e.parsed_result #fields that DID parse
                continue

            # log_error(f"LM supports function calling: {self.state.lm.supports_function_calling}")

            # Update prompt reuse statistics
            if len(self.state.lm.history) > 0:
                # log_error(f"DEBUG: {json.dumps(self.state.lm.history[-1]["messages"], indent=4)}")
                def first_difference(s1, s2):
                    for i, (a, b) in enumerate(zip(s1, s2)):
                        if a != b:
                            return i
                    return min(len(s1), len(s2))

                    # if len(s1) != len(s2):
                    #     return min(len(s1), len(s2))
                    # return None
                new_prompt = json.dumps(self.state.lm.history[-1]["messages"])
                reuse = first_difference(old_prompt, new_prompt)
                # log_error(f"(old_prompt: {len(old_prompt)}) (new_prompt {len(new_prompt)}) (difference at {first_difference(old_prompt, new_prompt)}): {old_prompt[:first_difference(old_prompt, new_prompt)]}")
                log_internal_event(f"[OAgent] (Previous prompt size: {len(old_prompt)}) (New prompt size: {len(new_prompt)}) (Reused {reuse} characters)")
                old_prompt = new_prompt
                max_prompt_size = max(max_prompt_size, len(new_prompt))
                self.state.metrics.reuses.append(float(reuse) / float(max_prompt_size))


            if action.next_tool_calls is None:
                action.next_tool_calls = dspy.ToolCalls(tool_calls=[])
            if len(action.next_tool_calls.tool_calls) == 0:
                working_memory += [{
                    "task": self.state.current.title,
                    "source": "self",
                    "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                    "input": action.goal,
                    "output": "If you mean to provide a final answer, use the `finish` tool."
                }]
                continue
                # return dspy.Prediction(report=action.reasoning.content, working_memory=self.working_memory)
            if self.state.paused:
                log_internal_event("[OAgent] Agent paused by user.")
                await self.state.control_event.wait()   # wait for signal that clears pause

            if previous_working_memory_size != len(self.working_memory):
                # The caller has injected something in working memory, repeat agent step
                log_internal_event(f"[OAgent] Detected external injection in working memory for [{task.title}]. Letting agent know.")
                continue

            # 5. Run tools, collect results and update dataset
            # self.working_memory += await self.run_tools(
            new_dataset_entries, report = await self.run_tools(
                action=action
            )
            if len(new_dataset_entries) > 0:
                self.working_memory += new_dataset_entries
                # self.state.session += [item["input"] for item in new_dataset_entries]

            # Catch final answer
            if report:
                output = dspy.Prediction(
                    report=report,
                    working_memory=self.working_memory,
                    # memory=self.memory
                )
                break

            # # Update native trajectory
            # self.trajectory = dspy.History(messages=episodic_memory + self.working_memory)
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
            #             self.working_memory += entries
            #     except AdapterParseError as e:
            #         log_error(f"[OAgent] Error: {e.__cause__}")
            #         self.working_memory += [
            #             {"question": e.__cause__}
            #         ]
            #         continue
            #     # finished = True
            # # self.working_memory = []   # reset dataset

        log_internal_event(f"[OAgent] Refreshing session with new memory items.")
        # self.state.session += [
        #     item
        #     for item in self.working_memory
        #     if item not in self.state.session
        # ]

        # 7. Signal agent budget exhaustion or error
        if remaining_iters == 0:
            output = dspy.Prediction(
                # report=f"Execution ran out of budget (max {self.max_iters} steps). The step you provided may have been too complex.",
                report=f"The step ({task.task}) was unable to complete because it is too complex.",
                working_memory=self.working_memory,
                # memory=self.memory,
                # failure=True
            )
        # else:
        #     output = dspy.Prediction(report="", working_memory[], failure=True)
        self.state.metrics.sizes.append(max_prompt_size)   # update metrics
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
        # self.state.tasks[self.state.current.title]["trajectory"] += [action.goal]
        # expansion = False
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
                        # self.memory_update_due = False
            if tool_output is None:
                log_error(f"[OAgent] Tool [{call.name}] not found, letting agent observe the mistake.")
                tool_output = f"Tool `{call.name}` does not exist."
                tool_error = True
            # Intercept finish and stop there
            if call.name == "finish":
                return [], tool_output
                # if tool_output["approved"]:
                #     log_internal_event(f"[OAgent] Caught user approved report: [{tool_output}]")
                #     return [], tool_output["report"]
                # else:
                #     log_internal_event(f"[OAgent] Caught user feedback on report: [{tool_output}]")
                #     # override tool output with user feedback
                #     tool_output = tool_output["report"]

            # Update dataset in native history compatible format
            # self.trajectory_cursor += 1
            tool_calls += [
                {
                    # "id": str(self.trajectory_cursor),
                    # "call_id": str(self.trajectory_cursor),
                    "id": json.dumps({"goal": action.goal, "name": call.name, "args": call.args}),
                    "call_id": json.dumps({"goal": action.goal, "name": call.name, "args": call.args}),
                    "name": call.name,
                    "args": call.args,
                    "value": tool_output,
                    "is_error": tool_error
                }
            ]
            # self.memory_update_due = True
            # else:
            #     log_internal_event(f"[OAgent] Did not register [{call.name}] in tool call buffer for better efficiency.")
            # self.discovered_tools += [call.name]        # this implicitly discovers when called without previous discovery (blind call)
            log_internal_event(f"[OAgent] Caught tool output: {tool_output[:50]} ... (more output)")
        # return [
        #     {
        #         "tool_calls": {
        #             "tool_calls": tool_calls,
        #             "tool_call_results": tool_calls
        #         }
        #     }
        # ], None
        # if len(self.working_memory) > 1 and not expansion:
        #     log_internal_event("[OAgent] Non-expansion detected, hiding previous batches.")
        #     # Reset visibility of input-output items (all hidden except persistent)
        #     self.working_memory = [
        #         item | {"hidden": True if not item.get("procedural") else False}
        #         for item in self.working_memory
        #     ]

        # # Batched outputs
        return [
            {
                "task": self.state.current.title,
                "source": "user" if ("escalate" in [call["name"] for call in tool_calls]) else "world",
                # "source": "world",
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                # When a question situation arrives, user must be able to navigate through the memory to provide a good answer. That includes tool calls.
                "tools": [
                    {"name": call["name"], "args": call["args"]}
                    for call in tool_calls
                ],
                "input": action.goal,
                "output": [
                    call["value"]
                    for call in tool_calls
                ],
                # "procedural": ("escalate" in [call["name"] for call in tool_calls]) or tool_error,
                "procedural": ("escalate" in [call["name"] for call in tool_calls]),
                "hidden": False     # latest outputs are visible
            }
            # | ({"procedural": True} if call["name"] == "escalate" or tool_error else {})                            # only escalation persists across agents
            # | ({"visible": min(len(call["value"]), 50)} if call["name"] != "expand_output" else {})    # output expansion report is never trimmed
            # | {"hidden": False}    # new outputs are visible
        ], None

        # Return new outputs
        # return [
        #     {
        #         "input": action.goal,
        #         "output": call["value"],
        #     } 
        #     | ({"procedural": "true"} if call["name"] == "escalate" or call["is_error"] else {})                            # only escalation persists across agents
        #     # | ({"visible": min(len(call["value"]), 50)} if call["name"] != "expand_output" else {})    # output expansion report is never trimmed
        #     | {"hidden": False}    # new outputs are visible
        #     for call in tool_calls
        # ], None

    async def access_memory(self, indexes: list[int]):
        """
        Access the content of memory items.
        
        Args:
            indexes: the list of integers containing the indexes of the memories.
        """
            # input_name: the content of the `input` field of the item in memory that you want to expand the output of.

        # # make sure indexes match non-procedural memories in the same order that they are presented to the agent calling this tool
        # for idx, item in enumerate(self.working_memory):
        #     if idx in indexes:
        #         item["hidden"] = False
        # return f"Accessed memory items {indexes} (see above)."
        return [
            {
                "idx": idx,
                "timestamp": item.get("timestamp"),
                "description": item["input"],
                "content": item["output"]
            }
            for idx, item in enumerate(self.working_memory)
            if idx in indexes
        ]

        # if not any([item["input"] == input_name for item in self.working_memory]):
        #     return f"Input [{input_name}] does not exist in memory."
        # for item in self.working_memory:
        #     if item["input"] == input_name:
        #         # if not item.get("visible") or item["visible"] == len(item["output"]):
        #         if not item.get("hidden"):
        #             return f"Output of input [{input_name}] is already fully expanded."
        #         else:
        #             # item["visible"] = min(len(item["output"]), item["visible"]+50)
        #             item["hidden"] = False
        #             return f"Output of input [{input_name}] was expanded."
        # self.working_memory = [
        #     item if item["input"] != "input" else item | {"visible": min(len(item["output"], item["visible"]+50))}
        #     for item in self.working_memory
        # ]

    # async def update_knowledge(self, task: Task, tool_error: bool):
    #     """
    #     Roll a new version of the knowledge and return it.
    #     """
    #     # Discovery updates the tool signatures at the next agent iteration
    #     # If not only discovery then it's worth rolling the memory
    #     # if any([tool_call["name"] != "describe_tools" for tool_call in tool_calls]) and not tool_error:
    #     if not tool_error and self.memory_update_due:
    #         log_internal_event(f"[OAgent] Updating memory canvas (trajectory_changed: {self.memory_update_due}) (tool_error: {tool_error}).")
    #         self.state.tasks[task.title]["state"] = "learning"    # flag task as learning
    #         pred = await self.roll.acall(
    #             # trajectory=dspy.History(messages=latest_tool_calls), # this gives error if an empty list of toll calls is provided
    #             trajectory=self.trajectory, # this gives error if an empty list of toll calls is provided
    #             working_memory=self.memory,
    #             task={
    #                 "task": task.title,                 # this never changes, anchors the problem even after repeated self-learning steps
    #                 "suggestions": task.task
    #             },
    #         )
    #         self.state.tasks[task.title]["state"] = "awake"       # restore task state
    #         self.memory_update_due = False
    #         return pred.new_working_memory
    #     else:
    #         log_internal_event(f"[OAgent] Skipping memory canvas update (trajectory_changed: {self.memory_update_due}) (tool_error: {tool_error}).")
    #         self.memory_update_due = False
    #         return self.memory

    # async def finish(self, report: str, open_points: list, failure: bool):
    # async def finish(self, report: str):
    async def finish(self, report: str):
        """
        Call this when you are done.

        Args:
            report: the full report to satisfy the task.
        """
        return report
        # Call this when the task is complete.
            # anomalies: list of anomalies, if any, happened during tool calls.
            # tooltips: transferable lessons based on this experience, if any, to get fewer tool errors.
            # tooltips: transferable lessons based on this experience, if any, to better use the available tools next time you are presented with similar tasks
            # lessons: transferable lessons, if any, to do better next time you are presented with similar tasks
            # lessons: a list of strings, containing any new thing that you learned about the environment.
        # Call this tool when you have exhausted all possible options to complete the task.
        # some tips to avoid repeating mistakes from in this run, in future iterations of this task.
        # if anomalies is not None:
        #     log_internal_event("[OAgent] Updating dataset")
        #     self.working_memory += anomalies
        #     # log_internal_event("[OAgent] Dataset updated")
        # self.state.session.append(report)

        # # TODO: merge `finish` with `escalate` (both require user feedback anyway)
        # return report

        # self.state.memory.append({
        #     "task": self.state.current.title,
        #     "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        #     "source": "agent",
        #     "output": report 
        # })
        # await self.state.situation_event.wait()
        # self.state.situation_event.clear()  # signal backend

        # if self.state.resolution is None:
        #     # User approved, let report flow to memory
        #     return {"approved": True, "report": report}
        # else:
        #     # User refused, remember this and keep agent running
        #     return {"approved": False, "report": self.state.resolution}

    # async def publish(self, message: str, kind: str) -> str|None:
    #     """
    #     Publish an important message to the board.
        
    #     Args:
    #         message: the content of the message
    #         kind: the kind of message, either `question` or `report`.
    #     """

    #     resolution = await self.resolve(message=message)
    #     if kind == "question":
    #         return resolution
    #     elif kind == "report":
    #         if resolution is None:
    #             # return
    #         else:
    #             # continue agent loop

    # async def resolve(self, message: str):
    #     """Wait for users to resolve a message"""
    #     self.state.situation = {
    #         "type": "review",
    #         "task": self.state.current.title,
    #         "output": message
    #     }
    #     log_internal_event(f"[SITUATION] {self.state.situation}")
    #     await self.state.situation_event.wait()
    #     self.state.situation_event.clear()  # signal backend
    #     return self.state.resolution


    async def describe_tools(self, names: list[str]):
        """Get full descriptions of some extra_tools, by tool name."""
        update_action_metrics(state=self.state, action_count=1)
        # available_tool_names = [tool.name for tool in self.external_tools]
        matches = [
            # {"name": tool.name, "desc": tool.desc, "args": tool.args}
            {"name": tool.name, "desc": tool.desc}
            for tool in self.external_tools
            if tool.name in names
        ]
        log_internal_event(f"[OAgent] Discovered tools: {names}")
        # await self.state.actions.put({"task": self.state.current.title, "data": "Describing tools..."})
        self.discovered_tools += names
        return json.dumps(matches) if len(matches) > 0 else f"No descriptions for tools named: {names} found. Descriptions are available for the following tool names: {[tool.name for tool in self.external_tools]}"

    async def escalate(self, question: str):
        """
        Escalate to the user with clear reasons, when faced with blocking issues and unable to complete the task.
        It is forbidden to ask the user to solve the task for you.
        """
        update_action_metrics(state=self.state, action_count=1)
        # Escalate to the user for feedback.
        try:
            original_situation = self.state.situation.copy()    # shallow copy, references to memories are still shared
            self.state.situation = {
                "type": "question",
                "question": question
            }
            log_internal_event(f"[SITUATION] {json.dumps(self.state.situation, indent=4)}")
            await self.state.situation_event.wait()
            self.state.situation = original_situation      # clear situation so backend knows
            answer = self.state.resolution
            self.state.situation_event.clear()
            self.state.situation = None
        except Exception as e:
            log_error(f"User error: {e}")
            self.state.error = f"User escalation is failing, this is most likely a bug: {e}"
            raise e

        return f"User: {answer}"

    # async def get_memory(self):
    #     """Get the current state of the memory"""
    #     return json.dumps(self.memory)
    # async def add_memory(self, memory: str):
    #     """Add a memory when new information is available."""
    #     entry = {"idx": len(self.memory), "memory": memory}
    #     if memory not in [item["memory"] for item in self.memory]:
    #         self.memory += [entry]
    #     else:
    #         log_internal_event(f"[OAgent Memory] Memory [{memory}] already present, skipping addition.")
    #     return f"Added memory: {entry}"
    # async def delete_memory(self, idx: str):
    #     """Delete a memory by idx, when the information contained in it is proven to be false."""
    #     self.memory = [
    #         entry
    #         for entry in self.memory
    #         if entry["idx"] != idx
    #     ]
    #     return f"Deleted memory with id: {idx}"
    # async def amend_memory(self, idx: int, memory: str):
    #     """Amend a memory by idx, to reuse an existing piece of memory with some changes"""
    #     amended_entry = {"idx": idx, "memory": memory}
    #     self.memory = [
    #         entry if entry["idx"] != idx else amended_entry
    #         for entry in self.memory
    #     ]
    #     return f"Amended memory: {amended_entry}"