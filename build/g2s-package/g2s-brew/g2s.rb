class G2s < Formula
  desc "Toolbox for geostatistical simulations"
  homepage "https://gaia-unil.github.io/G2S/"
  url "https://github.com/GAIA-UNIL/G2S/archive/06f8c83e49bf23034e666d93025a7f4b984afe3b.tar.gz"
  version "1.0.1"
  sha256 "8a0f6aa596b5c57cc8443f55188a55e2bdbfe19a2a58438a161c9818d8c7772c"
  license "GPL-3.0-only"
  head "https://github.com/GAIA-UNIL/G2S.git", branch: "master"

  depends_on "cppzmq" => :build
  depends_on "fftw"
  depends_on "jsoncpp"
  depends_on "zeromq"

  uses_from_macos "zlib"

  on_macos do
    depends_on "libomp"
  end

  def install
    # Older source archives fetch cppzmq from master unless this header exists.
    cp formula_opt_include("cppzmq")/"zmq.hpp", "include/zmq.hpp"

    # Homebrew supplies the include and library paths. Keep the project's
    # CXXFLAGS, including per-worker flags, and let make use Homebrew's job limit.
    args = ["USE_CURL=no"]
    args += ["LIBINC=-Xclang -fopenmp", "LIB_PATH=-lomp"] if OS.mac?
    system "make", "-C", "build", "c++", *args

    launcher = "build/g2s-package/g2s-brew/g2s"
    # Older launchers advertise a nonexistent command and start a real server
    # for "g2s server --help", which can erase data from other runs.
    if File.read(launcher).include?("  g2s start\n")
      inreplace launcher do |s|
        s.gsub! "  g2s start\n", ""
        s.gsub!(/^  -To n .*$/, "  -To n       Set the ZeroMQ socket timeout in seconds")
        s.gsub! 'if [ -z "$1" ]', 'if [[ "$1" == server && "$2" =~ ^(-h|--help)$ ]] || [ -z "$1" ]'
      end
    end
    bin.install launcher
    libexec.install "build/c++-build/g2s_server"

    # Only register the native CPU workers in this build. pyDev and the
    # distributed QS launchers require separate build options and runtimes.
    optional = %w[./pyDev ./qs_prepare.sh ./qs_decentralized.py ./qs_decentralized_slurm.py]
    entries = File.readlines("build/algosName.config").reject do |line|
      line.strip.empty? || line.start_with?("#", "/") || optional.include?(line.split[1])
    end
    entries.map { |line| line.split.fetch(1) }.uniq.each do |worker|
      libexec.install "build/c++-build/#{worker}"
    end
    (libexec/"algosName.config").write entries.join
  end

  service do
    run [opt_libexec/"g2s_server", "-kod"]
    keep_alive true
  end

  test do
    # Starting a server would clean shared /tmp/G2S data, even on a different port.
    assert_match "Usage: g2s", shell_output("#{bin}/g2s --help")
    assert_predicate libexec/"g2s_server", :executable?
    (libexec/"algosName.config").each_line do |line|
      assert_predicate libexec/line.split.fetch(1), :executable?
    end
    assert_match "Echo Sampling", shell_output("#{libexec}/es --help") if (libexec/"es").exist?
    system libexec/"test", "-sampling", "1D"
  end
end
