/// UserProfile class used to set and get user profile data
/// arguments: username, email, plants
/// Username: User's username (String)
/// Email: User's email (String)
/// Plants: User's plants (Map)
///
class UserProfile {
  String? username;
  String? email;
  Map? settings;
  Map? plants;

  UserProfile({this.username, this.email, this.plants, this.settings});

  String get getUsername => username!;
  set setUsername(String username) => this.username = username;
  String get getEmail => email!;
  set setEmail(String email) => this.email = email;
  Map get getPlants => plants!;
  set setPlants(Map plants) => this.plants = plants;
  Map get getSettings => settings!;
  set setSettings(Map settings) => this.settings = settings;

  Map<String, dynamic> toJson() => {
        'username': username,
        'email': email,
        'plants': plants,
      };

  UserProfile.fromJson(Map<String, dynamic> json);
}
