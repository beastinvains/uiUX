import { IoIosArrowBack } from "react-icons/io";
import { Link } from "react-router-dom";
import BlurText from "../components/fogtext.jsx";
import { useState } from "react";

function Login() {
  const handleAnimationComplete = () => {
    console.log("Animation completed!");
  };
  const [role, setRole] = useState("patient");


  return (
    <div className="min-h-screen relative bg-transparent text-white">

      {/* Back Arrow - Top Left */}
      <Link
        to="/"
        className="absolute top-4 left-4 text-2xl text-[#13678A] hover:text-[#012030] z-20"
      >
        <IoIosArrowBack className=" size-12"/>
      </Link>

      {/* Top Center Title */}
      <div className="pt-1 flex justify-center">
        <BlurText
          text="Welcome to MED"
          delay={150}
          animateBy="words"
          direction="top"
          onAnimationComplete={handleAnimationComplete}
          className="text-5xl pb-2 font-extrabold text-[#012030] text-center"
        />
      </div>

      {/* Login Panel */}
      <div className="flex justify-center px-1">
        <div className="w-full max-w-md bg-[#45C4B0] rounded-xl shadow-lg px-4 py-1 flex flex-col gap-3">
          <h2 className="text-[#012030] text-3xl font-mono font-bold text-center">
            LOGIN
          </h2>

          <div className="flex flex-col gap-3">
            <label className="text-white font-semibold text-sm">CHOOSE USER</label>

            <div className="grid grid-cols-2 gap-2">
              {[
                { id: "patient", label: "Patient" },
                { id: "doctor", label: "Doctor" },
                { id: "pharmacy", label: "Pharmacy" },
                { id: "insurance", label: "Insurance" },
              ].map((item) => (
                <label
                  key={item.id}
                  className={`flex items-center gap-2 p-3 rounded-lg cursor-pointer border ${
                    role === item.id
                      ? "bg-[#012030] border-[#9AEBA3] text-white"
                      : "bg-[#9AEBA3] text-black border-transparent"
                  }`}
                >
                  <input
                    type="radio"
                    name="role"
                    value={item.id}
                    checked={role === item.id}
                    onChange={() => setRole(item.id)}
                    className="hidden"
                  />
                  <span className="font-medium">{item.label}</span>
                </label>
              ))}
            </div>
          </div>

          <label className="text-white font-semibold text-sm">ENTER EMAIL/USERNAME</label>
          <input
            type="text"
            placeholder="Username"
            className="w-full p-3 rounded bg-[#9AEBA3] text-black outline-none focus:ring-2 focus:ring-blue-300"
          />
          <label className="text-white font-semibold text-sm">ENTER PASSWORD</label>
          <input
            type="password"
            placeholder="Password"
            className="w-full p-3 rounded bg-[#9AEBA3] text-black outline-none focus:ring-2 focus:ring-blue-300"
          />

          <button className="bg-[#012030] text-white py-3 rounded font-bold hover:bg-opacity-90 transition">
            SUBMIT
          </button>
          <label className="text-white font-semibold text-sm text-center">
            create an account? <Link to="/signin" className="text-blue-200 underline hover:text-[#012030]">Sign In</Link>
          </label>
        </div>
      </div>

    </div>
  );
}

export default Login;
