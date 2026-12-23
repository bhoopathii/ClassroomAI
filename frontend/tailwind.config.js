/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          '-apple-system',
          'BlinkMacSystemFont',
          '"SF Pro Display"',
          '"SF Pro Text"',
          '"Inter"',
          'system-ui',
          'sans-serif',
        ],
        mono: [
          '"SF Mono"',
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Monaco',
          'Consolas',
          'monospace',
        ],
      },
      colors: {
        canvas: '#FFFFFF',
        surface: {
          DEFAULT: '#FFFFFF',
          subtle: '#F7F7F8',
          muted: '#F7F7F8',
        },
        ink: {
          DEFAULT: '#111111',
          secondary: '#6E6E73',
        },
        accent: {
          DEFAULT: '#111111',
          hover: '#2B2B2B',
          tint: '#F7F7F8',
        },
        hairline: '#E5E5E7',
      },
      boxShadow: {
        subtle: '0 1px 2px rgba(0, 0, 0, 0.03)',
        elevated: '0 8px 24px rgba(0, 0, 0, 0.08)',
      },
    },
  },
  plugins: [],
}
