from dataclasses import dataclass, field


@dataclass
class FlagList:
    """
    Represents a collection of flags with an optional message.
    Attributes:
        flags (List[str]): A list of string flags.
        message (str | None): An optional message.
    """
    flags: list[str] = field(default_factory=list)
    message: str | None = None

    def add_flag(self, flag: str) -> None:
        """Adds a flag to the list if it's not already present."""
        if flag not in self.flags:
            self.flags.append(flag)
    
    def remove_flag(self, flag: str) -> None:
        """Removes a flag from the list if it exists."""
        if flag in self.flags:
            self.flags.remove(flag)

    def has_flag(self, flag: str) -> bool:
        """Checks if a flag is present in the list."""
        return flag in self.flags

    def get_list(self) -> list[str]:
        """Returns the list of flags."""
        return self.flags
    
    def has_flags(self) -> bool:
        """Checks if the list of flags is empty."""
        return bool(self.flags)
    
    def length(self) -> int:
        """Returns the length of the list of flags."""
        return len(self.flags)
    
    def get_message(self) -> str | None:
        """Returns the message associated with the flags."""
        return self.message
    
    def merge(self, other: 'FlagList') -> None:
        """Merges another Flags object into this one."""
        for flag in other.flags:
            self.add_flag(flag)
        if other.message:
            if self.message:
                self.message += f"\n{other.message}"
            else:
                self.message = other.message

