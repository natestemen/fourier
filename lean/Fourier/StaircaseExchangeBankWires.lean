import Fourier.StaircaseExchangeBankHeader

/-!
# Fixed wiring of both Boolean evaluations

All reused work wires are in the zero bank of the prefix. The
inactive choices are direct references to constants and to one
adjacent vertex. The activation wire is common to both evaluations.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open CliffordT Staircase.Cauchy

namespace Mux
open Prefix
variable {m n c q d w k : ℕ} {dst : Fin k ↪ Fin (full m n c q d w)} (M : Mux dst)

def tap (i : Fin M.count) := M.wires ((i.castAdd (M.active.size+3*k)).castAdd k)
def work (j : Fin (M.active.size+3*k)) := M.wires ((Fin.natAdd M.count j).castAdd k)

structure Wired (fire : Fin (full m n c q d w))
    (alternative : Fin k → Fin (full m n c q d w)) : Prop where
  control : M.tap M.gate = fire
  answer : M.tap ∘ M.alt = alternative
  scratch : ∀ j, ∃ i, M.work j = aux m n c q d w i

variable {M} {fire : Fin (full m n c q d w)} {alt : Fin k → Fin (full m n c q d w)}
    (R : Wired M fire alt) (B : Banks c) (e : Bits (vertexSize m)) (x : Bits d)
    (y : Bits n) (v : Bits (file m c q))

include R

theorem clean_input : M.clean (Prefix.raw B e x y v w) := by
  intro j
  obtain ⟨i,hi⟩ := R.scratch j
  change Prefix.raw B e x y v w (M.work j) = false
  rw [hi,Prefix.scratch]

theorem enabled :
    M.selected (Prefix.raw B e x y v w) = Prefix.raw B e x y v w fire := by
  change Prefix.raw B e x y v w (M.tap M.gate) = _
  rw [R.control]

theorem bypass : M.pass (Prefix.raw B e x y v w) = Prefix.raw B e x y v w ∘ alt := by
  change Prefix.raw B e x y v w ∘ (M.tap ∘ M.alt) = _
  rw [R.answer]

end Mux

open Prefix
variable {m n c q d w : ℕ} {s : Array.Slot} {xs : List Array.Slot} {hs : s ∈ Array.order c q}

structure Ports (m n c q d w : ℕ) (s : Array.Slot) (hs : s ∈ Array.order c q)
    (blank : Bits n) (j : ℕ) where
  forward : Mux (Control.front n (size m c d w+file m c q))
  backward : Mux ((index s hs).target m n (size m c d w))
  send : forward.Wired (enable m n c q d w s hs) (constant m n c q d w ∘ blank)
  read : backward.Wired (enable m n c q d w s hs) (restore m n c q d w j)

namespace Ports
variable {blank : Bits n} {j : ℕ} (Q : Ports m n c q d w s hs blank j)
    (B : Banks c) (e : Bits (vertexSize m)) (x : Bits d) (v : Bits (file m c q))

def load : Load m n (size m c d w) c q (index s hs) :=
  ⟨Q.forward.writer,Q.backward.writer⟩

def cost := Q.forward.active.size + Q.backward.active.size

theorem load_size : Q.load.size = Q.cost+3*(n+(vertexSize m+1)) := by
  change Q.forward.active.size + 3*n + (Q.backward.active.size+3*(vertexSize m+1)) = _
  unfold cost;ring

def Answers (xs : List Array.Slot) (y : Bits n) : Prop :=
  Q.forward.arithmetic (Prefix.raw B e x (fun _ => false) v w) = y ∧
  Q.backward.arithmetic (Prefix.raw B e x y (clear s xs v) w) = v ∘ (index s hs).chosen m

theorem on {y : Bits n} (live : (actual B s).isSome = true) (answers : Q.Answers B e x v xs y) :
    Q.load.Computes s xs (pack B e x w) v y := by
  refine ⟨Q.forward.on (Mux.clean_input Q.send _ _ _ _ _) ?_ answers.1,
    Q.backward.on (Mux.clean_input Q.read _ _ _ _ _) ?_ answers.2⟩
  · exact (Mux.enabled Q.send _ _ _ _ _).trans ((Prefix.selected _ _ _ _ _ hs).trans live)
  · exact (Mux.enabled Q.read _ _ _ _ _).trans ((Prefix.selected _ _ _ _ _ hs).trans live)

theorem off (idle : actual B s = none)
    (neighbor : fallback j e (clear s xs v) = v ∘ (index s hs).chosen m) :
    Q.load.Computes s xs (pack B e x w) v blank := by
  refine ⟨Q.forward.off (Mux.clean_input Q.send _ _ _ _ _) ?_ ?_,
    Q.backward.off (Mux.clean_input Q.read _ _ _ _ _) ?_ ?_⟩
  · refine (Mux.enabled Q.send _ _ _ _ _).trans ((Prefix.selected _ _ _ _ _ hs).trans ?_)
    simp [idle]
  · refine (Mux.bypass Q.send _ _ _ _ _).trans ?_
    exact funext (fun i => literal _ _ _ _ _ (blank i))
  · refine (Mux.enabled Q.read _ _ _ _ _).trans ((Prefix.selected _ _ _ _ _ hs).trans ?_)
    simp [idle]
  · exact (Mux.bypass Q.read _ _ _ _ _).trans ((previous _ _ _ _ _ j).trans neighbor)

end Ports
end Fourier.Staircase.Exchange.OpenRun.Padding
