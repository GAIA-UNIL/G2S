# frozen_string_literal: true

# Run from docs/ with Ruby and librsvg when the saved simulations change.
# Both scientific grids are embedded at their native resolution.
require "base64"
require "fileutils"
require "open3"
require "yaml"

def grid(path, x, size, label)
  png = Base64.strict_encode64(File.binread(path))
  y = 310 - size / 2
  <<~SVG
    <rect x="#{x-2}" y="#{y-2}" width="#{size+4}" height="#{size+4}" fill="#9ad8fd"/>
    <image x="#{x}" y="#{y}" width="#{size}" height="#{size}" xlink:href="data:image/png;base64,#{png}"/>
    <text x="#{x+size/2}" y="#{y+size+45}" text-anchor="middle" font-size="24">#{label}</text>
  SVG
end

examples = YAML.load_file("_data/simulations.yml")
FileUtils.mkdir_p("assets/social")
{
  "g2s" => ["qs", "The GeoStatistical", "Server", "Simulation from training images"],
  "qs" => ["qs", "QuickSampling", "on Strebelle", "Simulate a channel network"],
  "es" => ["es", "Echo Sampling", "on Stone", "Reproduce a stone texture"],
}.each do |key, (example, first, second, caption)|
  data = examples.fetch(example)
  size = data.fetch("size")
  input = data.fetch("image")
  output = data.fetch("result")
  card = <<~SVG
    <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1200" height="630">
      <defs>
        <pattern id="grid" width="38" height="38" patternUnits="userSpaceOnUse">
          <path d="M38 0H0V38" stroke="#fff" stroke-opacity=".13" fill="none"/>
        </pattern>
        <linearGradient id="blue" x2="1" y2="1">
          <stop stop-color="#2167ae"/><stop offset="1" stop-color="#0f345c"/>
        </linearGradient>
      </defs>
      <rect width="1200" height="630" fill="url(#blue)"/>
      <rect width="1200" height="630" fill="url(#grid)"/>
      <g font-family="Helvetica, Arial, sans-serif" fill="#fff">
        <text x="60" y="106" font-size="44" font-weight="bold">G2S</text>
        <path d="M60 146h86" stroke="#9ddcff" stroke-width="5"/>
        <g font-size="54" letter-spacing="-1" font-weight="bold">
          <text x="60" y="276">#{first}</text>
          <text x="60" y="345">#{second}</text>
        </g>
        <text x="60" y="408" fill="#dbedff" font-size="27">#{caption}</text>
        #{grid("../browser/deploy/assets/#{input}.png", 824-size, size, "#{input} input")}
        <path d="M842 310h34m-12-12 12 12-12 12" fill="none" stroke="#fff" stroke-width="4"/>
        #{grid("assets/images/#{output}", 894, size, "#{example.upcase} simulation")}
        <text x="60" y="565" fill="#d4eaff" font-size="22">GAIA · University of Lausanne</text>
      </g>
    </svg>
  SVG
  _, error, status = Open3.capture3("rsvg-convert", "-o", "assets/social/#{key}.png", :stdin_data => card)
  abort(error) unless status.success?
end
