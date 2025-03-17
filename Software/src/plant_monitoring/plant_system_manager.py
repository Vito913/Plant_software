"""Manages multiple PlantMonitoringSystem instances."""

import logging
import threading
import time

from src.used_types import PlantInfo
from src.utils.logging_config import get_component_logger

from .plant_monitoring_system import PlantMonitoringSystem

type PlantSystems = dict[int, PlantMonitoringSystem]
type Threads = dict[int, threading.Thread]


class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""

    def __init__(self) -> None:
        self.logger = get_component_logger("monitor", "manager", level=logging.INFO)
        self.logger.info("Initializing Plant System Manager", extra={"component": "manager"})
        self.plant_systems: PlantSystems = {}
        self.threads: Threads = {}
        self.logger.debug("Plant System Manager initialized", extra={"component": "manager"})

    def add_plant_system(self, plant_system: PlantMonitoringSystem) -> None:
        """Add a PlantMonitoringSystem to the manager."""
        agent_id = plant_system.agent.agent_id
        plant_id = plant_system.plant_id
        self.plant_systems[agent_id] = plant_system
        self.logger.info(
            "Added PlantMonitoringSystem",
            extra={
                "agent_id": agent_id,
                "plant_id": plant_id,
                "agent_type": plant_system.agent.profile.agent_type.value,
                "total_systems": len(self.plant_systems),
                "component": "manager",
            },
        )

    def get_all_systems(self) -> list[PlantInfo]:
        """Get all PlantMonitoringSystem instances."""
        systems = []
        self.logger.debug(
            "Getting all plant systems",
            extra={
                "system_count": len(self.plant_systems),
                "component": "manager",
            },
        )

        for agent_id, plant_system in self.plant_systems.items():
            info: PlantInfo = {
                "agent_id": agent_id,
                "agent_type": plant_system.agent.profile.agent_type.value,
                "plant_type": plant_system.agent.profile.plant_type,
            }
            systems.append(info)

        if not systems:
            self.logger.warning("No plant monitoring systems found", extra={"component": "manager"})
            msg = "No PlantMonitoringSystem instances found."
            raise ValueError(msg)

        self.logger.debug(
            "Retrieved all plant systems",
            extra={
                "system_count": len(systems),
                "agent_ids": [sys["agent_id"] for sys in systems],
                "component": "manager",
            },
        )
        return systems

    def get_plant_system(self, agent_id: int) -> PlantMonitoringSystem:
        """Get the PlantMonitoringSystem for the given agent ID."""
        self.logger.debug(
            "Retrieving plant system",
            extra={
                "agent_id": agent_id,
                "available_systems": len(self.plant_systems),
                "component": "manager",
            },
        )

        plant_system = self.plant_systems.get(agent_id)
        if plant_system is None:
            self.logger.error(
                "Plant system not found",
                extra={
                    "agent_id": agent_id,
                    "available_agent_ids": list(self.plant_systems.keys()),
                    "component": "manager",
                },
            )
            msg = f"No PlantMonitoringSystem found for Agent ID: {agent_id}"
            raise ValueError(msg)

        self.logger.debug(
            "Retrieved plant system",
            extra={
                "agent_id": agent_id,
                "plant_id": plant_system.plant_id,
                "component": "manager",
            },
        )
        return plant_system

    def start_system(self, agent_id: int) -> None:
        """Start the PlantMonitoringSystem for the given agent ID."""
        start_time = time.time()
        self.logger.info(
            "Starting plant system",
            extra={
                "agent_id": agent_id,
                "component": "manager",
            },
        )

        plant_system = self.get_plant_system(agent_id)
        if agent_id in self.threads and self.threads[agent_id].is_alive():
            self.logger.warning(
                "System is already running",
                extra={
                    "agent_id": agent_id,
                    "thread_id": self.threads[agent_id].ident,
                    "thread_name": self.threads[agent_id].name,
                    "component": "manager",
                },
            )
            return

        # Set running flag before starting thread
        plant_system.running = True

        # Create and start thread
        thread = threading.Thread(target=plant_system.run, name=f"PlantThread-{agent_id}", daemon=True)
        # Store thread before starting it
        self.threads[agent_id] = thread

        self.logger.debug(
            "Starting plant system thread",
            extra={
                "agent_id": agent_id,
                "thread_name": thread.name,
                "component": "manager",
            },
        )

        thread.start()

        # Give thread time to initialize
        time.sleep(1)

        if not thread.is_alive():
            del self.threads[agent_id]
            plant_system.running = False
            self.logger.error(
                "Thread failed to start",
                extra={
                    "agent_id": agent_id,
                    "thread_name": thread.name,
                    "component": "manager",
                },
            )
            msg = f"Thread failed to start for Agent ID {agent_id}"
            raise RuntimeError(msg)

        elapsed = time.time() - start_time
        self.logger.info(
            "Plant system started successfully",
            extra={
                "agent_id": agent_id,
                "thread_id": thread.ident,
                "elapsed_ms": round(elapsed * 1000, 2),
                "component": "manager",
            },
        )

    def stop_system(self, agent_id: int) -> None:
        """Stop the PlantMonitoringSystem for the given agent ID."""
        self.logger.info(
            "Stopping plant system",
            extra={
                "agent_id": agent_id,
                "component": "manager",
            },
        )

        plant_system = self.get_plant_system(agent_id)
        if agent_id in self.threads:
            thread = self.threads[agent_id]
            self.logger.debug(
                "Stopping thread",
                extra={
                    "agent_id": agent_id,
                    "thread_id": thread.ident,
                    "thread_name": thread.name,
                    "component": "manager",
                },
            )

            start_time = time.time()
            plant_system.running = False
            self.threads[agent_id].join(timeout=5.0)

            # Check if thread stopped
            if self.threads[agent_id].is_alive():
                self.logger.warning(
                    "Thread did not stop within timeout period",
                    extra={
                        "agent_id": agent_id,
                        "thread_id": thread.ident,
                        "timeout_seconds": 5.0,
                        "component": "manager",
                    },
                )
            else:
                elapsed = time.time() - start_time
                self.logger.info(
                    "Thread stopped successfully",
                    extra={
                        "agent_id": agent_id,
                        "elapsed_ms": round(elapsed * 1000, 2),
                        "component": "manager",
                    },
                )

            del self.threads[agent_id]
        else:
            self.logger.warning(
                "System is not running",
                extra={
                    "agent_id": agent_id,
                    "running_systems": list(self.threads.keys()),
                    "component": "manager",
                },
            )

    def start_all_systems(self) -> None:
        """Start all PlantMonitoringSystem instances."""
        self.logger.info(
            "Starting all plant systems",
            extra={
                "system_count": len(self.plant_systems),
                "agent_ids": list(self.plant_systems.keys()),
                "component": "manager",
            },
        )

        start_time = time.time()
        started_count = 0
        failed_count = 0

        for agent_id in list(self.plant_systems.keys()):
            try:
                self.start_system(agent_id)
                started_count += 1
            except Exception as e:
                failed_count += 1
                self.logger.exception(
                    "Failed to start system",
                    extra={
                        "agent_id": agent_id,
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "component": "manager",
                    },
                )

        elapsed = time.time() - start_time
        self.logger.info(
            "Completed starting all systems",
            extra={
                "started_count": started_count,
                "failed_count": failed_count,
                "elapsed_ms": round(elapsed * 1000, 2),
                "component": "manager",
            },
        )

    def stop_all_systems(self) -> None:
        """Stop all PlantMonitoringSystem instances."""
        self.logger.info(
            "Stopping all plant systems",
            extra={
                "system_count": len(self.threads),
                "agent_ids": list(self.threads.keys()),
                "component": "manager",
            },
        )

        start_time = time.time()
        stopped_count = 0

        for agent_id in list(self.threads.keys()):
            try:
                self.stop_system(agent_id)
                stopped_count += 1
            except Exception as e:
                self.logger.exception(
                    "Error stopping system",
                    extra={
                        "agent_id": agent_id,
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "component": "manager",
                    },
                )

        elapsed = time.time() - start_time
        self.logger.info(
            "Completed stopping all systems",
            extra={
                "stopped_count": stopped_count,
                "elapsed_ms": round(elapsed * 1000, 2),
                "component": "manager",
            },
        )

    def get_status(self, agent_id: int) -> str:
        """Get the status of the PlantMonitoringSystem for the given agent ID."""
        self.logger.debug(
            "Checking system status",
            extra={
                "agent_id": agent_id,
                "component": "manager",
            },
        )

        if agent_id in self.threads and self.threads[agent_id].is_alive():
            status = "running"
        elif agent_id in self.plant_systems:
            status = "stopped"
        else:
            status = "not found"

        self.logger.debug(
            "System status",
            extra={
                "agent_id": agent_id,
                "status": status,
                "component": "manager",
            },
        )

        return status

    def stop_all(self) -> None:
        """Stop all PlantMonitoringSystem instances."""
        self.logger.info(
            "Stopping all plant systems (emergency stop)",
            extra={
                "system_count": len(self.plant_systems),
                "component": "manager",
            },
        )

        start_time = time.time()
        systems_count = 0

        for system in self.plant_systems.values():
            system.running = False
            systems_count += 1

        elapsed = time.time() - start_time
        self.logger.info(
            "Emergency stop complete for all systems",
            extra={
                "systems_count": systems_count,
                "elapsed_ms": round(elapsed * 1000, 2),
                "component": "manager",
            },
        )
