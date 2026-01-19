import { IoIosArrowBack } from "react-icons/io";
import { Link, useNavigate } from "react-router-dom";
import BlurText from "../components/fogtext.jsx";
import { useState } from "react";
import { supabase } from "../lib/supabase";

function Signup() {
  const navigate = useNavigate();

  const [role, setRole] = useState("patient");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // ✅ Simple validation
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

  // 🔐 Supabase signup
  const handleSignup = async () => {
    setError("");
    if (!isValid()) return;

    setLoading(true);

    const { error } = await supabase.auth.signUp({
      email,
      password,
      options: {
        data: {
          role: role, // stored in user metadata
        },
      },
    });

    setLoading(false);

    if (error) {
      setError(error.message);
      return;
    }

    alert("Signup successful! Check your email.");
    navigate("/login");
  };

  return (
    <div className="min-h-screen relative bg-transparent text-white">

      {/* Back Arrow */}
      <Link
        to="/"
        className="absolute top-4 left-4 text-2xl text-[#13678A] hover:text-[#012030]"
      >
        <IoIosArrowBack className="size-12" />
      </Link>

      {/* Title */}
      <div className="pt-5 flex justify-center">
        <BlurText
          text="Create Account"
          delay={150}
          animateBy="words"
          direction="top"
          className="text-5xl font-mono font-bold text-[#012030]"
        />
      </div>

      {/* Signup Panel */}
      <div className="flex justify-center px-1">
        <div className="w-full max-w-md bg-[#45C4B0] rounded-xl shadow-lg px-8 py-4 flex flex-col gap-3">

          <h2 className="text-[#012030] text-3xl font-mono font-bold text-center">
            SIGN UP
          </h2>

          {/* Role */}
          <p className="text-white font-semibold text-sm">Sign up as</p>
          <div className="grid grid-cols-2 gap-3">
            {["patient", "doctor", "pharmacy", "insurance"].map((r) => (
              <label
                key={r}
                className={`p-3 rounded-lg cursor-pointer text-center border ${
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
          <input
            type="email"
            placeholder="Email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full p-3 rounded bg-[#9AEBA3] text-black outline-none"
          />

          {/* Password */}
          <input
            type="password"
            placeholder="Password (min 6 chars)"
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
            onClick={handleSignup}
            disabled={loading}
            className="bg-[#012030] text-white py-3 rounded font-bold disabled:opacity-60"
          >
            {loading ? "Creating..." : "CREATE ACCOUNT"}
          </button>

          <p className="text-sm text-center text-white">
            Already have an account?{" "}
            <Link to="/login" className="underline text-blue-200">
              Login
            </Link>
          </p>

        </div>
      </div>
    </div>
  );
}

export default Signup;
