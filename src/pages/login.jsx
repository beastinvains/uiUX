import { IoIosArrowBack } from "react-icons/io";
import { Link, useNavigate } from "react-router-dom";
import BlurText from "../components/fogtext.jsx";
import { useState } from "react";
import { supabase } from "../lib/supabase";

function Login() {
  const navigate = useNavigate();

  const [role, setRole] = useState("patient");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  // 🔐 Simple validation
  const isValid = () => {
    if (!email || !password) {
      setError("Email and password are required");
      return false;
    }
    if (password.length < 6) {
      setError("Password must be at least 6 characters");
      return false;
    }
    return true;
  };

  // 🔑 Supabase login
  const handleSubmit = async () => {
    setError("");
    if (!isValid()) return;

    setLoading(true);

    const { error } = await supabase.auth.signInWithPassword({
      email,
      password,
    });

    setLoading(false);

    if (error) {
      setError(error.message);
      return;
    }

    // Optional: store role locally
    localStorage.setItem("role", role);

    navigate("/dashboard");
  };

  return (
    <div className="min-h-screen relative text-white">
      <Link
        to="/"
        className="absolute top-4 left-4 text-2xl text-[#13678A] hover:text-[#012030]"
      >
        <IoIosArrowBack className="size-12" />
      </Link>

      <div className="pt-1 flex justify-center">
        <BlurText
          text="Welcome to MED"
          delay={150}
          animateBy="words"
          direction="top"
          className="text-5xl pb-2 font-extrabold text-[#012030]"
        />
      </div>

      <div className="flex justify-center px-1">
        <div className="w-full max-w-md bg-[#45C4B0] rounded-xl shadow-lg px-4 py-4 flex flex-col gap-3">

          <h2 className="text-[#012030] text-3xl font-mono font-bold text-center">
            LOGIN
          </h2>

          {/* Role */}
          <label className="text-white font-semibold text-sm">CHOOSE USER</label>
          <div className="grid grid-cols-2 gap-2">
            {["patient", "doctor", "pharmacy", "insurance"].map((r) => (
              <label
                key={r}
                className={`p-3 rounded cursor-pointer border text-center ${
                  role === r
                    ? "bg-[#012030] text-white border-[#9AEBA3]"
                    : "bg-[#9AEBA3] text-black"
                }`}
              >
                <input
                  type="radio"
                  name="role"
                  className="hidden"
                  checked={role === r}
                  onChange={() => setRole(r)}
                />
                {r}
              </label>
            ))}
          </div>

          {/* Email */}
          <label className="text-white font-semibold text-sm">
            ENTER EMAIL
          </label>
          <input
            type="email"
            placeholder="email@example.com"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full p-3 rounded bg-[#9AEBA3] text-black outline-none"
          />

          {/* Password */}
          <label className="text-white font-semibold text-sm">
            ENTER PASSWORD
          </label>
          <input
            type="password"
            placeholder="Password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full p-3 rounded bg-[#9AEBA3] text-black outline-none"
          />

          {/* Error */}
          {error && (
            <p className="text-red-700 text-sm font-semibold text-center">
              {error}
            </p>
          )}

          <button
            onClick={handleSubmit}
            disabled={loading}
            className="bg-[#012030] text-white py-3 rounded font-bold disabled:opacity-60"
          >
            {loading ? "Logging in..." : "SUBMIT"}
          </button>

          <p className="text-sm text-center text-white">
            Create an account?{" "}
            <Link to="/signup" className="underline text-blue-200">
              Sign up
            </Link>
          </p>

        </div>
      </div>
    </div>
  );
}

export default Login;
