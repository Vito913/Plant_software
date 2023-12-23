from fastapi_users import schemas

class UserRead(schemas.BaseUser[int]):
    # Include additional fields here if necessary
    pass

class UserCreate(schemas.BaseUserCreate):
    # This remains unchanged as the ID is not used during user creation
    pass

class UserUpdate(schemas.BaseUserUpdate):
    # This remains unchanged as well
    pass
class UserDelete(schemas.BaseUserDelete):
    # Add a new class for deleting users
    pass
