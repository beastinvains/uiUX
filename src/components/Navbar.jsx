import { Link } from "react-router-dom";

function Navbar() {
  return (
    <nav className="relative z-20  p-4">
      <div className="container mx-auto flex justify-between text-[#f7f7f7] font-semibold">
        <span className="font-bold">BrandLogo</span>
        <div className="flex gap-6">
          <Link className="flex items-center justify-center bg-amber-50 text-blue-500 rounded-lg px-4 py-2" to="/">Home</Link>
          <Link to="/about">About</Link>
          <Link to="/login">Login</Link>
        </div>
      </div>
    </nav>
  );

}

export default Navbar;
