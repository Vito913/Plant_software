"""FlagList class for managing a list of flags and an optional message."""

from dataclasses import dataclass, field


@dataclass
class FlagList:
    """Represents a collection of flags with an optional message.

    Attributes:
        flags (List[str]): A list of string flags.
        message (str | None): An optional message.
    """

    flags: list[str] = field(default_factory=list)
    message: str | None = None

    def add_flag(self, flag: str) -> None:
        """Adds a flag to the list if it's not already present.

        Args:
            flag (str): The flag to add.
        """
        if flag not in self.flags:
            self.flags.append(flag)

    def has_flags(self) -> bool:
        """Checks if the list of flags is empty."""
        return bool(self.flags)

    def remove_specific_flag(self, flag: str) -> None:
        """Removes a specific flag from the list.

        Args:
            flag (str): The flag to remove.
        """
        if flag in self.flags:
            self.flags.remove(flag)

    # check for specific flag and return boolean
    def has_flag(self, flag: str) -> bool:
        """Checks if a specific flag is present in the list.

        Args:
            flag (str): The flag to check for.
        """
        return flag in self.flags

    def merge(self, other: "FlagList") -> None:
        """Merges another Flags object into this one."""
        for flag in other.flags:
            self.add_flag(flag)
        if other.message:
            if self.message:
                self.message += f"\n{other.message}"
            else:
                self.message = other.message

    def length(self) -> int:
        """Returns the number of flags in the list."""
        return len(self.flags)

    def to_dict(self) -> dict[str, list[str] | str | None]:
        """Converts the FlagList to a dictionary representation."""
        return {
            "flags": self.flags,
            "message": self.message,
        }

    def check_if_in_mapping(self, mapping: dict[str, str]) -> list[str]:
        """Checks if any flags are in the provided mapping and updates the message.

        Args:
            mapping (dict[str, str]): A mapping of flags to messages.
        """
        messages = []
        for flag in self.flags:
            if flag in mapping:
                # Don't overwrite the message if it's a "hi" flag and we already have a message
                if flag != "hi" or not self.message:
                    self.message = mapping[flag]
                messages.append(mapping[flag])
            else:
                msg = f"Flag '{flag}' not found in mapping."
                raise ValueError(msg)
        return messages
