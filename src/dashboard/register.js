const form = document.getElementById("register-form");
const errorBox = document.getElementById("error");
const successBox = document.getElementById("success");
const registerButton = document.getElementById("register-button");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  errorBox.textContent = "";
  successBox.textContent = "";

  const username = document.getElementById("username").value.trim();
  const password = document.getElementById("password").value;
  const confirmPassword = document.getElementById("confirm-password").value;

  if (password !== confirmPassword) {
    errorBox.textContent = "The passwords do not match.";
    return;
  }

  if (password.length < 12 || password.length > 128) {
    errorBox.textContent = "Password must be between 12 and 128 characters.";
    return;
  }

  registerButton.disabled = true;
  registerButton.textContent = "Creating account...";

  try {
    const response = await fetch("/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });

    if (response.ok) {
      form.reset();
      successBox.textContent = "Account created successfully. You can now sign in.";
      registerButton.textContent = "Account created";
      return;
    }

    let message = "Registration failed. Please try again.";

    try {
      const data = await response.json();
      if (typeof data.detail === "string") {
        message = data.detail;
      }
    } catch (parseError) {
      // Keep the generic message if the response is not JSON.
    }

    errorBox.textContent = message;
  } catch (error) {
    errorBox.textContent = "Could not reach the server. Please try again.";
  } finally {
    if (!successBox.textContent) {
      registerButton.disabled = false;
      registerButton.textContent = "Create account";
    }
  }
});
