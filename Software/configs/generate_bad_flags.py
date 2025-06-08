#!/usr/bin/env python3
"""
Generate a comprehensive 'bad day' scenario for plant monitoring system.
Creates 159 flag entries demonstrating problematic plant conditions while
respecting all timing constraints and flag generation logic.
"""

import json
import random
from datetime import datetime, timedelta

class BadFlagsGenerator:
    def __init__(self):
        # All valid flags from the system
        self.all_flags = [
            'wake', 'sleep', 'huh', 'll', 'tl', 'wl', 'wat', 'wh', 'tu', 'mv', 
            'hd', 'lmh', 'dr', 'drs', 'vhl', 'hl', 'hs', 'hh', 'th', 'fr', 
            'or', 'lvpd', 'hvpd', 'nlh', 'nmv', 'nwat'
        ]
        
        # Night-only flags (can only occur during sleep periods)
        self.night_flags = {'nlh', 'nmv', 'nwat'}
        
        # Wake/sleep cycle flags
        self.cycle_flags = {'wake', 'sleep'}
        
        # Draft sequence flags (dr must come before drs)
        self.draft_flags = {'dr', 'drs'}
        
        # Water sequence flags (wl -> wat -> wh)
        self.water_flags = {'wl', 'wat', 'wh'}
        
        # Environmental stress flags
        self.environmental_flags = {'ll', 'tl', 'vhl', 'hl', 'hs', 'hh', 'th', 'hd'}
        
        # Movement and trends
        self.movement_flags = {'mv', 'tu', 'lmh'}
        
        # Compound conditions
        self.compound_flags = {'fr', 'or', 'lvpd', 'hvpd'}
        
        # Timing constraints (in seconds)
        self.timing_constraints = {
            'immediate': 10,      # wake, sleep, wat, huh
            'environmental': 300, # ll, tl, vhl, hl, hs, hh, th, hd
            'trends': 3600,       # dr, drs, mv, tu, lmh, fr, or, lvpd, hvpd
            'inactivity': 1800    # huh (30 minutes)
        }
        
        # Start date and times
        self.start_date = datetime(2025, 4, 4, 7, 0, 0)  # April 4, 2025 7:00 AM
        self.wake_time = 7  # 7 AM
        self.sleep_time = 23  # 11 PM
        
        self.flags_data = []
        self.current_time = self.start_date
        self.is_awake = True
        self.last_flag_times = {}
        
    def can_add_flag(self, flag, current_time):
        """Check if a flag can be added based on timing constraints and rules."""
        # Check night-only flags
        if flag in self.night_flags and self.is_awake:
            return False
            
        # Check timing constraints
        constraint_type = self.get_constraint_type(flag)
        min_interval = self.timing_constraints[constraint_type]
        
        if flag in self.last_flag_times:
            time_diff = (current_time - self.last_flag_times[flag]).total_seconds()
            if time_diff < min_interval:
                return False
                
        return True
    
    def get_constraint_type(self, flag):
        """Get the timing constraint type for a flag."""
        if flag in {'wake', 'sleep', 'wat', 'huh'}:
            return 'immediate'
        elif flag in self.environmental_flags:
            return 'environmental'
        else:
            return 'trends'
    
    def add_flag_entry(self, flags, time_offset_minutes=0, time_offset_seconds=0):
        """Add a flag entry with proper timing."""
        if time_offset_minutes or time_offset_seconds:
            self.current_time += timedelta(minutes=time_offset_minutes, seconds=time_offset_seconds)
        
        # Validate all flags can be added
        valid_flags = []
        for flag in flags:
            if self.can_add_flag(flag, self.current_time):
                valid_flags.append(flag)
                self.last_flag_times[flag] = self.current_time
        
        if valid_flags:
            entry = {
                "flags": valid_flags,
                "flag_time": self.current_time.strftime("%Y-%m-%dT%H:%M:%S+01:00")
            }
            self.flags_data.append(entry)
            return True
        return False
    
    def generate_wake_sleep_cycle(self, day_offset=0):
        """Generate wake/sleep cycle for a day."""
        base_date = self.start_date + timedelta(days=day_offset)
        
        # Wake up
        wake_time = base_date.replace(hour=self.wake_time, minute=0, second=random.randint(0, 10))
        self.current_time = wake_time
        self.is_awake = True
        self.add_flag_entry(['wake'])
        
        return wake_time
    
    def add_sleep(self, day_offset=0):
        """Add sleep flag for the day."""
        base_date = self.start_date + timedelta(days=day_offset)
        sleep_time = base_date.replace(hour=self.sleep_time, minute=random.randint(0, 10), second=random.randint(0, 59))
        self.current_time = sleep_time
        self.is_awake = False
        self.add_flag_entry(['sleep'])
        return sleep_time
    
    def generate_water_stress_sequence(self):
        """Generate a realistic water stress sequence: wl -> wat -> wh."""
        # Water low detection
        self.add_flag_entry(['wl'], time_offset_minutes=random.randint(10, 30))
        
        # More water stress
        self.add_flag_entry(['wl'], time_offset_minutes=random.randint(5, 15))
        
        # Critical water low
        self.add_flag_entry(['wl', 'tu'], time_offset_minutes=random.randint(5, 10))
        
        # Watering detected (immediate after water stress)
        self.add_flag_entry(['wat'], time_offset_minutes=random.randint(1, 3))
        
        # Water high after watering
        self.add_flag_entry(['wh'], time_offset_minutes=random.randint(2, 5))
    
    def generate_environmental_stress(self):
        """Generate environmental stress conditions."""
        stress_combinations = [
            ['vhl', 'th'],  # Very high light + temperature high
            ['th', 'hvpd'], # Temperature high + high VPD
            ['vhl', 'hvpd'], # Very high light + high VPD
            ['hh', 'th'],   # Humidity high + temperature high
            ['vhl', 'hd'],  # Very high light + humidity down
            ['ll', 'tl'],   # Light low + temperature low
            ['hl', 'hh'],   # Humidity low + humidity high (fluctuation)
        ]
        
        for combination in stress_combinations:
            self.add_flag_entry(combination, time_offset_minutes=random.randint(10, 25))
    
    def generate_draft_sequence(self):
        """Generate draft detection sequence: dr -> drs."""
        # Initial draft detection
        self.add_flag_entry(['dr'], time_offset_minutes=random.randint(15, 30))
        
        # Draft with other conditions
        self.add_flag_entry(['dr', 'wl'], time_offset_minutes=random.randint(5, 10))
        
        # Movement during draft
        self.add_flag_entry(['mv', 'dr'], time_offset_minutes=random.randint(10, 20))
        
        # Draft settled
        self.add_flag_entry(['drs'], time_offset_minutes=random.randint(5, 15))
    
    def generate_compound_conditions(self):
        """Generate compound environmental conditions."""
        compounds = [
            ['fr'],         # Frost risk
            ['fr', 'or'],   # Frost risk + over risk
            ['or'],         # Over risk
            ['lvpd'],       # Low VPD
            ['hvpd'],       # High VPD
        ]
        
        for compound in compounds:
            self.add_flag_entry(compound, time_offset_minutes=random.randint(15, 30))
    
    def generate_movement_and_trends(self):
        """Generate movement and trend flags."""
        movements = [
            ['mv'],
            ['tu'],
            ['lmh'],
            ['mv', 'tu'],
            ['lmh', 'mv'],
        ]
        
        for movement in movements:
            self.add_flag_entry(movement, time_offset_minutes=random.randint(20, 40))
    
    def generate_inactivity_flags(self):
        """Generate inactivity flags (huh) at proper intervals."""
        for _ in range(3):
            self.add_flag_entry(['huh'], time_offset_minutes=random.randint(30, 45))
    
    def generate_night_disturbances(self):
        """Generate night-time disturbances during sleep."""
        if not self.is_awake:
            night_flags = [
                ['nlh'],        # Night light high
                ['nmv'],        # Night movement
                ['nwat'],       # Night watering
                ['nlh', 'nmv'], # Combined night issues
            ]
            
            for night_flag in night_flags:
                self.add_flag_entry(night_flag, time_offset_minutes=random.randint(30, 90))
    
    def generate_bad_day_scenario(self):
        """Generate a comprehensive 3-day bad scenario with 159 entries."""
        
        # Day 1: Severe stress day
        print("Generating Day 1: Severe environmental stress...")
        
        # Wake up
        self.generate_wake_sleep_cycle(0)
        
        # Early morning stress
        self.add_flag_entry(['ll', 'tl'], time_offset_minutes=5)
        
        # Water stress begins
        self.generate_water_stress_sequence()
        
        # Environmental stress escalates
        self.generate_environmental_stress()
        
        # Draft detection
        self.generate_draft_sequence()
        
        # Compound conditions
        self.generate_compound_conditions()
        
        # Movement issues
        self.generate_movement_and_trends()
        
        # Inactivity periods
        self.generate_inactivity_flags()
        
        # More late day stress
        self.add_flag_entry(['vhl', 'wl'], time_offset_minutes=20)
        self.add_flag_entry(['vhl', 'hvpd'], time_offset_minutes=15)
        self.add_flag_entry(['th', 'wl'], time_offset_minutes=20)
        
        # Another water sequence
        self.add_flag_entry(['wl'], time_offset_minutes=15)
        self.add_flag_entry(['wat'], time_offset_minutes=2)
        self.add_flag_entry(['wh', 'hh'], time_offset_minutes=3)
        
        # More environmental stress
        self.add_flag_entry(['fr', 'wh'], time_offset_minutes=15)
        self.add_flag_entry(['or'], time_offset_minutes=15)
        self.add_flag_entry(['mv', 'wh'], time_offset_minutes=15)
        
        # Late day conditions
        self.add_flag_entry(['dr', 'or'], time_offset_minutes=20)
        self.add_flag_entry(['vhl', 'dr'], time_offset_minutes=15)
        self.add_flag_entry(['hvpd', 'th'], time_offset_minutes=20)
        
        # Evening water stress
        self.add_flag_entry(['wl'], time_offset_minutes=20)
        self.add_flag_entry(['wl', 'tu'], time_offset_minutes=15)
        self.add_flag_entry(['mv', 'wl'], time_offset_minutes=15)
        
        # More late day stress
        self.add_flag_entry(['tl'], time_offset_minutes=20)
        self.add_flag_entry(['tl', 'hl'], time_offset_minutes=20)
        self.add_flag_entry(['dr', 'tl'], time_offset_minutes=20)
        self.add_flag_entry(['dr', 'hvpd'], time_offset_minutes=15)
        self.add_flag_entry(['mv'], time_offset_minutes=15)
        self.add_flag_entry(['drs', 'wl'], time_offset_minutes=15)
        self.add_flag_entry(['th', 'mv'], time_offset_minutes=15)
        self.add_flag_entry(['hh', 'th'], time_offset_minutes=20)
        self.add_flag_entry(['fr', 'mv'], time_offset_minutes=20)
        self.add_flag_entry(['tu'], time_offset_minutes=20)
        self.add_flag_entry(['wl', 'tu'], time_offset_minutes=20)
        self.add_flag_entry(['ll'], time_offset_minutes=25)
        self.add_flag_entry(['ll', 'tl'], time_offset_minutes=25)
        self.add_flag_entry(['dr'], time_offset_minutes=20)
        self.add_flag_entry(['dr', 'tl'], time_offset_minutes=20)
        self.add_flag_entry(['mv', 'll'], time_offset_minutes=25)
        self.add_flag_entry(['wl'], time_offset_minutes=20)
        self.add_flag_entry(['ll', 'wl'], time_offset_minutes=25)
        self.add_flag_entry(['tl', 'hl'], time_offset_minutes=25)
        
        # Sleep time
        self.add_sleep(0)
        
        # Night disturbances
        self.generate_night_disturbances()
        
        # Day 2: Recovery attempts with continued issues
        print("Generating Day 2: Recovery attempts...")
        
        self.generate_wake_sleep_cycle(1)
        
        # Morning stress continues
        self.add_flag_entry(['tl', 'wl'], time_offset_minutes=15)
        self.add_flag_entry(['dr'], time_offset_minutes=15)
        self.add_flag_entry(['dr', 'wl'], time_offset_minutes=15)
        self.add_flag_entry(['mv'], time_offset_minutes=15)
        self.add_flag_entry(['mv', 'dr'], time_offset_minutes=15)
        self.add_flag_entry(['wl', 'tu'], time_offset_minutes=15)
        self.add_flag_entry(['th'], time_offset_minutes=20)
        self.add_flag_entry(['vhl'], time_offset_minutes=20)
        self.add_flag_entry(['vhl', 'th'], time_offset_minutes=15)
        self.add_flag_entry(['hvpd', 'mv'], time_offset_minutes=15)
        self.add_flag_entry(['wl', 'hvpd'], time_offset_minutes=20)
        self.add_flag_entry(['hh'], time_offset_minutes=20)
        self.add_flag_entry(['hh', 'th'], time_offset_minutes=15)
        self.add_flag_entry(['fr'], time_offset_minutes=15)
        self.add_flag_entry(['fr', 'mv'], time_offset_minutes=20)
        self.add_flag_entry(['or', 'wh'], time_offset_minutes=15)
        self.add_flag_entry(['mv', 'or'], time_offset_minutes=20)
        self.add_flag_entry(['tl', 'hd'], time_offset_minutes=20)
        self.add_flag_entry(['dr', 'tl'], time_offset_minutes=20)
        self.add_flag_entry(['wl', 'dr'], time_offset_minutes=20)
        self.add_flag_entry(['vhl', 'wl'], time_offset_minutes=20)
        self.add_flag_entry(['th', 'mv'], time_offset_minutes=20)
        self.add_flag_entry(['hvpd'], time_offset_minutes=20)
        self.add_flag_entry(['hd', 'tu'], time_offset_minutes=20)
        self.add_flag_entry(['hs'], time_offset_minutes=20)
        self.add_flag_entry(['hs', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['tl', 'hs'], time_offset_minutes=20)
        self.add_flag_entry(['dr', 'hs'], time_offset_minutes=20)
        self.add_flag_entry(['mv', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['wl', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['vhl', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['th', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['hh', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['fr', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['or', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['lvpd', 'lmh'], time_offset_minutes=20)
        self.add_flag_entry(['hvpd', 'lmh'], time_offset_minutes=20)
        
        # Add more entries to reach closer to 159
        additional_stress = [
            ['ll', 'dr'], ['tl', 'mv'], ['wl', 'th'], ['vhl', 'hh'],
            ['hl', 'dr'], ['hs', 'mv'], ['th', 'dr'], ['hd', 'mv'],
            ['dr', 'fr'], ['mv', 'or'], ['tu', 'lvpd'], ['lmh', 'hvpd'],
            ['wl', 'fr'], ['vhl', 'or'], ['th', 'lvpd'], ['hh', 'hvpd'],
            ['dr', 'wh'], ['mv', 'wat'], ['tu', 'wh'], ['lmh', 'wat'],
            ['ll', 'wh'], ['tl', 'wat'], ['vhl', 'wh'], ['hl', 'wat'],
            ['hs', 'wh'], ['th', 'wat'], ['hd', 'wh'], ['hh', 'wat'],
            ['fr', 'wat'], ['or', 'wh'], ['lvpd', 'wat'], ['hvpd', 'wh']
        ]
        
        for stress in additional_stress:
            self.add_flag_entry(stress, time_offset_minutes=random.randint(10, 25))
            if len(self.flags_data) >= 155:  # Leave room for final entries
                break
        
        # Final critical sequences
        self.add_flag_entry(['wl'], time_offset_minutes=15)
        self.add_flag_entry(['wat'], time_offset_minutes=2)
        self.add_flag_entry(['wh'], time_offset_minutes=3)
        
        # Final entry to reach exactly 159
        while len(self.flags_data) < 159:
            final_flags = random.choice([['huh'], ['mv'], ['tu'], ['lmh']])
            self.add_flag_entry(final_flags, time_offset_minutes=random.randint(5, 15))
    
    def save_to_file(self, filename):
        """Save the generated flags to a JSON file."""
        with open(filename, 'w') as f:
            json.dump(self.flags_data, f, indent=2)
        
        print(f"Generated {len(self.flags_data)} flag entries")
        
        # Print statistics
        unique_flags = set()
        for entry in self.flags_data:
            unique_flags.update(entry['flags'])
        
        print(f"Unique flags used: {len(unique_flags)}")
        print(f"Flags: {sorted(unique_flags)}")

def main():
    generator = BadFlagsGenerator()
    generator.generate_bad_day_scenario()
    generator.save_to_file('finalized_flags_bad.json')

if __name__ == "__main__":
    main()