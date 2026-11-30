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
from src.utils import State, ToolCall, update_action_metrics, require_approval, Task
from src.log import log_internal_event, log_error

class OAgent(dspy.Module):
    """Optimus-native agent, similar to Old-style (3.4) ReAct loop, but with full control"""
    def __init__(self, state: State, tools: list[dspy.Tool], discovery: bool = True, max_iters: int = 10):
        self.state = state
        self.discovery = discovery
        self.tools = tools
        self.metatools = [
            # dspy.Tool(self.clear_knowledge),
            dspy.Tool(self.describe_tools),
            dspy.Tool(self.finish)
        ] if discovery else [dspy.Tool(self.finish)]
        self.discovered_tools = []
        self.previous_tool_calls = None
        self.dataset = []

        class ActionSignature(dspy.Signature):
            """Perform the task, chaining the available tools."""
            knowledge: dict = dspy.InputField()
            trajectory: dspy.History = dspy.InputField()
            task: str = dspy.InputField()
            reasoning: dspy.Reasoning = dspy.OutputField()
            next_tool_calls: list[ToolCall] = dspy.OutputField(default_factory=list)

        self.action_signature = ActionSignature
        # self.action_signature = dspy.Signature(
        #     # "memories, available_tools, previous_tool_calls, task -> next_tool_call: ToolCall",
        #     "knowledge: dict, task -> reasoning: str, next_tool_calls: list[ToolCall] = []",
        #     # "knowledge: dict, task -> next_tool_call: ToolCall",
        #     custom_types={"ToolCall": ToolCall},
        #     instructions=f"Perform the task, chaining the available tools."
        # )
        self.act = dspy.Predict(self.action_signature)

    async def aforward(self, task: Task, info: list, **kwargs):
        """Agent loop"""
        self.discovered_tools = []    # clear list of discovered tools
        self.previous_tool_calls = dspy.History(messages=[])
        tool_count = 0

        # Present previous agent outputs as tool calls
        tool_calls = []
        tool_call_results = []
        for item in info:
            tool_calls += [
                {"id": str(tool_count)} | item
            ]
            tool_call_results += [
                {"call_id": str(tool_count)} | item
            ]
            self.previous_tool_calls.messages.append(
                {
                    "tool_calls": {
                        "tool_calls": tool_calls,
                        "tool_call_results": tool_call_results
                    }
                }
            )

        while True:
            # Reset tool call buffers
            tool_calls = []
            tool_call_results = []

            log_internal_event(f"[OAgent] Trajectory size is {len(info + self.previous_tool_calls.messages)}")
            # Choose one tool
            log_internal_event(f"[OAgent] Choosing tools among {[tool.name for tool in self.metatools + self.tools]}")
            current_task = task.task
            if self.discovery:
                # display meta tools and discoverable tools
                knowledge = {
                    "meta_tools": [
                       {"name": tool.name, "desc": tool.desc, "args": tool.args}
                        for tool in self.metatools
                    ],
                    "discoverable_tools": [
                        {"name": tool.name, "args": list(tool.args.keys())}
                        for tool in self.tools
                    ],
                }
            else:
                # display all tools
                knowledge = {
                    "tools": [
                        {"name": tool.name, "desc": tool.desc, "args": tool.args}
                        for tool in self.metatools + self.tools
                    ]
                }
            if self.state.paused:
                log_internal_event(f"[OAgent] Agent paused by user.")
                await self.state.control_event.wait()   # wait for signal that clears pause
            # Call the dspy module
            action = await self.act.acall(
                knowledge=knowledge | {
                    "suggestions": task.task,   # this is a canvas that the LLM controls, optimized on self-learned lessons and user tips
                    # "current_trajectory": info + self.previous_tool_calls
                },
                trajectory=self.previous_tool_calls,
                # reference task object, so any change between steps is caught
                task=task.title,                # this never changes, anchors the problem even after repeated self-learning steps
                # task=task.task  # reference task object, so any change between steps is caught
            )
            if self.state.paused:
                log_internal_event(f"[OAgent] Agent paused by user.")
                await self.state.control_event.wait()   # wait for signal that clears pause
            if current_task != task.task:
                # Task has changed between agent steps
                log_internal_event(f"[OAgent] Task changed: [{task.task}]")
                continue    # skip and let observe new task

            for call in action.next_tool_calls:
                try:
                    # Find matching tool
                    tool_output = None
                    tool_error = False
                    for tool in self.metatools + self.tools:
                        if tool.name == call.name:
                            # call the tool if found
                            try:
                                tool_count += 1
                                log_internal_event(f"[OAgent] Calling tool [{call.name}] (risky: {call.risky}) (count: {tool_count})")
                                if not call.risky:
                                    tool_output = await tool.acall(**call.args)
                                    # if self.state.parent.title != self.state.current.title:
                                    #     self.state.tasks[self.state.parent.title]["trajectory"] += [call.goal]
                                    self.state.tasks[self.state.current.title]["trajectory"] += [call.goal]
                                else:
                                    gated_tool = dspy.Tool(
                                        require_approval(self.state, tool=tool, goal=call.goal),
                                        name=tool.name,
                                        desc=tool.desc,
                                        args=tool.args,
                                        arg_types=tool.arg_types
                                    )
                                    tool_output = await gated_tool.acall(**call.args)
                            except* Exception as eg:
                                log_error(f"[OAgent] Tool error: {eg.exceptions}")
                                tool_output = str(eg)
                                tool_error = True
                    if tool_output is None:
                        log_error(f"[OAgent] Tool [{call.name}] not found, letting agent observe the mistake.")
                        tool_output = f"Tool `{call.name}` does not exist."

                    # Update separate tool_calls and tool_call_results to adhere to native tool calling formats
                    tool_calls += [
                        {"id": str(tool_count)} |
                        # (
                        #     {"signature": await self.describe_tools(call.name)}
                        #     if call.name not in self.discovered_tools
                        #     else {}
                        # ) |
                        asdict(call)
                    ]
                    tool_call_results += [
                        {"call_id": str(tool_count)} | {"name": call.name, "value": tool_output, "is_error": False}
                    ]
                    # self.previous_tool_calls.messages.append(
                    #     # {"id": len(self.previous_tool_calls)+1} |
                    #     (
                    #         {"signature": await self.describe_tools(call.name)}
                    #         if call.name not in self.discovered_tools
                    #         else {}
                    #     ) |
                    #     asdict(call) |
                    #     {"output": tool_output}
                    # )
                    self.discovered_tools += [call.name]
                    # Catch signal that ends agent loop
                    if call.name == "finish" and not tool_error:
                        # tool_output of finish tool is the answer
                        output = dspy.Prediction(
                            final_answer=tool_output["final_answer"],
                            dataset=self.dataset,
                            failure=tool_output["failure"]
                        )
                        return output
                    else:
                        log_internal_event(f"[OAgent] Caught tool output: {tool_output[:50]} ... (more output)")
                except AdapterParseError as e:
                    log_error(f"[OAgent] Error: {e.__cause__}")
                    # self.previous_tool_calls += [{"error": str(e.__cause__)}]
                    # self.previous_tool_calls.messages.append(
                    #     # {"id": len(self.previous_tool_calls)+1} |
                    #     (
                    #         {"signature": await self.describe_tools(call.name)}
                    #         if call.name not in self.discovered_tools
                    #         else {}
                    #     ) |
                    #     asdict(call) |
                    #     {"error": str(e.__cause__)}
                    # )
                    tool_calls += [
                        {"id": str(tool_count)} |
                        # (
                        #     {"signature": await self.describe_tools(call.name)}
                        #     if call.name not in self.discovered_tools
                        #     else {}
                        # ) |
                        asdict(call)
                    ]
                    tool_call_results += [
                        {"call_id": str(tool_count)} | {"name": call.name, "value": str(e.__cause__), "is_error": True}
                    ]

                    # Let LLM see call syntax mistakes
                    # e.__cause__     # which shape failed
                    # e.lm_response   # full raw response
                    # e.parsed_result #fields that DID parse

            # If no tools were called, record reasoning and suggest the `finish` tool
            if len(action.next_tool_calls) == 0:
                # self.previous_tool_calls.messages.append(
                #     # {"id": len(self.previous_tool_calls)+1} |
                #     {"reasoning": action.reasoning, "output": "You must use the `finish` tool to confirm your answer."}
                # )
                tool_count += 1
                tool_calls = [
                    {"id": str(tool_count)} | {"name": "No tool call"}
                ]
                tool_call_results = [
                    {"call_id": str(tool_count)} | {
                        "name": "No tool call",
                        "value": {
                            # "reasoning": action.reasoning,
                            "output": "You must use the `finish` tool to confirm your answer."
                        },
                        "is_error": True
                    }
                ]

            # Update trajectory in standard dspy.History format (leverages native model chat templates that they were trained on)
            self.previous_tool_calls.messages.append(
                {
                    "tool_calls": {
                        "tool_calls": tool_calls,
                        "tool_call_results": tool_call_results
                    }
                }
            )
        # except Exception as e:
        #     log_error(f"[OAgent] Critical error: {e}")
        output = dspy.Prediction(final_answer="", dataset=[], failure=True)
        return output


    # async def finish(self, final_answer: str, open_points: list, failure: bool):
    async def finish(self, final_answer: str, failure: bool = False):
        """
        Call this when the task is complete.

        Args:
            final_answer: the final answer to the task.
            failure: flag the answer as a failure to complete the task.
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

        return {"final_answer": final_answer, "failure": failure}

    async def describe_tools(self, names: list[str]):
        """Get full descriptions of the most promising discoverable_tools, by tool name."""
        update_action_metrics(state=self.state, action_count=1)
        available_tool_names = [tool.name for tool in self.tools]
        matches = [
            {"name": tool.name, "desc": tool.desc, "args": tool.args}
            for tool in self.tools
            if tool.name in names
        ]
        log_internal_event(f"[OAgent] Discovered tools: {names}")
        # await self.state.actions.put({"task": self.state.current.title, "data": "Describing tools..."})
        self.discovered_tools += names
        return matches if len(matches) > 0 else f"No tools named: {names} found. Descriptions are available for the following tool names: {[tool.name for tool in self.tools]}"

    # async def clear_trajectory(self, ids: list[int]):
    #     """
    #     Signal all the items in the current trajectory that are distracting you or weighing you down.

    #     Args:
    #         ids: ID numbers of the pieces of trajectory to get rid of 
    #     """
    #     # Rebuild filtered trajectory
    #     self.previous_tool_calls = [
    #         piece
    #         for piece in self.previous_tool_calls
    #         if piece["id"] not in ids
    #     ]
    #     return f"Trajectory items with ids: {ids} removed."


    # async def list_tools(self):
    #     """Get the list of available tools."""
    #     update_action_metrics(state=self.state, action_count=1)
    #     list_of_tools = [
    #         {
    #             "name": tool.name,
    #             "args": list(tool.args.keys())
    #         }
    #         for tool in self.tools
    #     ]
    #     # + [{"reminder": "Remember to wrap tools around `run_tools`."}]
    #     log_internal_event(f"[OPTIMUS] Listing tools: {list_of_tools}")
    #     await self.state.actions.put({"task": self.state.current.title, "data": "Listing tools..."})
    #     return list_of_tools

    # async def run_tools(self, calls: list[ToolCall]):
    #     """
    #     Run a list of tools by name.
    #     When iterating, submit the single largest list of calls possible.
    #     """
    #     update_action_metrics(state=self.state, action_count=len(calls))
    #     # Split as many tool calls as possible in multiple items in the call list.
    #     # Split repetitive or looping operations into multiple items in the calls list.
    #     list_flag = False   # track if tools already listed to avoid spam in the same batch
    #     output = []
    #     for call in calls:
    #         log_internal_event(f"[OPTIMUS] Trying to call tool {call}")
    #         log_internal_event(f"[OPTIMUS] Discovered tools: {self.state.discovered_tools}")
    #         try:
    #             # 1. Find matching tools by name (and their approval-gated counterparts)
    #             match = [tool for tool in self.tools if tool.name == call.name]
    #             # gated_match = [tool for tool in gated_mcp_tools if tool.name == call.name]
    #             if len(match) > 0:
    #                 # Run the first matching tool
    #                 # Check if all args exist in signature
    #                 if all([arg in list(match[0].args.keys()) for arg in list(call.args.keys())]):
    #                     # Stream call goal
    #                     await self.state.actions.put({"task": self.state.current.title, "data": call.goal})
    #                     if not call.risky:
    #                         # Direct call if read only and previously reviewed task
    #                         log_internal_event(f"[OPTIMUS] Tool call [{call.name}] advertised as read-only.")
    #                         # Await calls so it works both for async and sync
    #                         tool_output = await match[0].acall(**call.args)
    #                         # Add to trajectory without approval
    #                         # self.state.trajectory += [call.goal]
    #                         self.state.tasks[self.state.parent.title]["trajectory"] += [call.goal]
    #                         self.state.tasks[self.state.current.title]["trajectory"] += [call.goal]
    #                     else:
    #                         # Wait for user approval
    #                         log_internal_event(f"[OPTIMUS] Tool call [{call.name}] advertised as a change. Requiring approval.")
    #                         self.state.goal = call.goal  # register the goal for user interface
    #                         gated_tool = dspy.Tool(
    #                             require_approval(self.state, match[0], match[0].name),
    #                             name=match[0].name,
    #                             desc=match[0].desc,
    #                             args=match[0].args,
    #                             arg_types=match[0].arg_types
    #                         )
    #                         tool_output = await gated_tool.acall(**call.args)
    #                         if not tool_output:
    #                             return f"Tool call denied by user. Reason: {self.state.resolution}"
    #                         else:
    #                             self.state.tasks[self.state.parent.title]["trajectory"] += [call.goal]
    #                             self.state.tasks[self.state.current.title]["trajectory"] += [call.goal]
    #                     log_internal_event(f"[OPTIMUS] Tool [{call.name}] output -> {tool_output[:50]}...")
    #                     # Update tool discovery with piggybacking
    #                     if call.name in self.state.discovered_tools:
    #                         log_internal_event(f"[OPTIMUS] [{call.name}] tool already discovered. Skipping piggybacking.")
    #                         output += [{
    #                             "goal": call.goal,
    #                             "name": call.name,
    #                             "args": call.args,
    #                             "output": tool_output
    #                         }]
    #                         # output += [tool_output]
    #                     else:
    #                         log_internal_event(f"[OPTIMUS] Piggybacking [{call.name}] description after running for the first time in this session.")
    #                         output += [
    #                             {
    #                                 "signature": await self.describe_tools([call.name]),
    #                                 "goal": call.goal,
    #                                 "name": call.name,
    #                                 "args": call.args,
    #                                 "output": tool_output
    #                             }
    #                         ]
    #                         # output += [tool_output]
    #                 else:
    #                     # Get here if LLM gave broken args
    #                     log_internal_event(f"[OPTIMUS] Tool call [{call.name}] violates signature")
    #                     output += [
    #                         {
    #                             "name": call.name,
    #                             "args": call.args,
    #                             "error": f"Error: wrong arguments for tool {call.name}. Either you are calling the wrong tool or you are providing the wrong arguments.",
    #                             # "signature": describe_tools([call.name]),
    #                         }
    #                     ]
    #             else:
    #                 # Get here if LLM gave broken tool name
    #                 output += [
    #                     {
    #                         "name": call.name,
    #                         "args": call.args,
    #                         "error": f"Error, tool name {call.name} does not exist."
    #                     } | {"available_tools": await self.list_tools()} if not list_flag else {}
    #                 ]
    #                 list_flag = True
    #         except Exception as e:
    #             # Land any unexpected exceptions here for the LLM to observe
    #             log_error(f"[OPTIMUS] Critical dynamic tool call error: {e}")
    #             output += [
    #                 {
    #                     "signature": await self.describe_tools([call.name]) if call.name in self.state.discovered_tools else f"See previous {call.name} description.",
    #                     "name": call.name,
    #                     "args": call.args,
    #                     "error": e
    #                 }
    #             ]
    #     log_internal_event(f"[OPTIMUS] Current trajectory: {self.state.tasks[self.state.parent.title]["trajectory"]}")
    #     # LLM observes good calls and bad calls
    #     return output
