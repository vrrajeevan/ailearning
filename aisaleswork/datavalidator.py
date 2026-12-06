class DataValidator:
    def __init__(self, data=None):
        self.data = data

    def validateemail(self, email):
        # Basic email validation logic
        if "@" in email and "." in email:
            return True
        return False