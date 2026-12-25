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
      transitionTimingFunction: {
        apple: 'cubic-bezier(0.22, 1, 0.36, 1)',
        'apple-press': 'cubic-bezier(0.2, 0, 0, 1)',
      },
      keyframes: {
        'page-enter': {
          '0%': { opacity: '0', transform: 'translate3d(0, 6px, 0)' },
          '100%': { opacity: '1', transform: 'translate3d(0, 0, 0)' },
        },
        'dropdown-in': {
          '0%': { opacity: '0', transform: 'translate3d(0, -6px, 0) scale(0.98)' },
          '100%': { opacity: '1', transform: 'translate3d(0, 0, 0) scale(1)' },
        },
        'modal-in': {
          '0%': { opacity: '0', transform: 'translate3d(0, 8px, 0) scale(0.98)' },
          '100%': { opacity: '1', transform: 'translate3d(0, 0, 0) scale(1)' },
        },
        'fade-in': {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        'slide-down': {
          '0%': { opacity: '0', transform: 'translate3d(0, -6px, 0)' },
          '100%': { opacity: '1', transform: 'translate3d(0, 0, 0)' },
        },
      },
      animation: {
        'page-enter': 'page-enter 220ms cubic-bezier(0.22, 1, 0.36, 1) both',
        'dropdown-in': 'dropdown-in 200ms cubic-bezier(0.22, 1, 0.36, 1) both',
        'modal-in': 'modal-in 240ms cubic-bezier(0.22, 1, 0.36, 1) both',
        'fade-in': 'fade-in 180ms cubic-bezier(0.22, 1, 0.36, 1) both',
        'slide-down': 'slide-down 200ms cubic-bezier(0.22, 1, 0.36, 1) both',
      },
    },
  },
  plugins: [],
}
