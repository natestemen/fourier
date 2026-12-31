import Fourier.StaircaseActiveWires

/-!
# From local shape conversion to both oracles in an active slot

A pair of Boolean programs is written once with local references.
Changing the slot or the length of the two banks changes only its
input references. Neither change costs a Boolean instruction.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT Prefix Port.Join

variable {m n c q d w k r : ℕ} {s : Array.Slot} (hs : s ∈ Array.order c q)

theorem connect_taps {dst : Fin r ↪ Fin (full m n c q d w)} (J : Boolean.Job k r)
    {f : Fin k → Fin (full m n c q d w)} (ok : ∀ i, Mux.Free dst (f i))
    (x : Bits (full m n c q d w)) :
    answer (connect J (fun i => Mux.position dst (ok i))) (x ∘ Mux.readWire dst) =
      answer J (x ∘ f) := by
  rw [connect_read]
  exact congrArg (answer J) (funext fun i => congrArg x (Mux.read_position dst (ok i)))

private theorem append_read {n p t : ℕ} (x : Bits n) (a : Fin p → Fin n) (b : Fin t → Fin n) :
    x ∘ Fin.append a b = Fin.append (x ∘ a) (x ∘ b) := by
  funext i
  cases i using Fin.addCases <;> simp only [Function.comp_apply,Fin.append_left,Fin.append_right]

variable (B : Banks c) (e : Bits (vertexSize m)) (x : Bits (d+1)) (y : Bits n)
    (v : Bits (file m c q))

theorem ends_read : Prefix.raw B e x y v w ∘ ends m n c q d w s = sides (x 0) s e v := by
  have get (z : ℕ) (j : Fin (vertexSize m)) :
      Prefix.raw B e x y v w (neighbor m n c q (d+1) w z j) = vertexAt z e v j := by
    have f := congrFun (previous (w := w) B e x y v z) j.succ
    simpa only [Function.comp_apply,restore,Fin.cons_succ,fallback] using f
  funext i
  cases i using Fin.cases with
  | zero =>
    simp only [Function.comp_apply,ends,Fin.cons_zero,sign,Prefix.raw,string,pack,toHeader,
      Fin.append_right,Fin.append_left,sides]
  | succ i =>
    cases i using Fin.addCases <;>
      simp only [Function.comp_apply,ends,sides,Fin.cons_succ,Fin.append_left,Fin.append_right,get]

theorem send_read :
    Prefix.raw B e x y v w ∘ send m n c q d w s hs =
      Fin.append (sides (x 0) s e v) (v ∘ (index s hs).chosen m) := by
  rw [send,append_read,ends_read,fieldWire,Prefix.raw,Touch.read]

theorem read_read :
    Prefix.raw B e x y v w ∘ read m n c q d w s = Fin.append (sides (x 0) s e v) y := by
  rw [read,append_read,ends_read,firstTarget,Prefix.raw,Load.front]

structure Pair (m n : ℕ) where
  forward : Boolean.Job (side m+(vertexSize m+1)) n
  inverse : Boolean.Job (side m+n) (vertexSize m+1)

namespace Pair
variable (A : Pair m n)

def price := A.forward.size+A.inverse.size

def place (d w : ℕ) (s : Array.Slot) (hs : s ∈ Array.order c q) :
    JobPair m n c q (d+1) w s hs where
  forward := connect A.forward (fun i => Mux.position _ (send_free m n c q d w s hs i))
  inverse := connect A.inverse (fun i => Mux.position _ (read_free m n c q d w s hs i))

theorem count (d w : ℕ) : (A.place d w s hs).cost = A.price := by
  simp only [JobPair.cost,place,connect_count,price]

def maps (a : Bits (side m)) (u : Bits (vertexSize m+1)) (z : Bits n) :=
  answer A.forward (Fin.append a u) = z ∧ answer A.inverse (Fin.append a z) = u

theorem answers (xs : List Array.Slot)
    (test : A.maps (sides (x 0) s e v) (v ∘ (index s hs).chosen m) y) :
    (A.place d w s hs).Answers B e x v xs y := by
  constructor
  · apply (connect_taps A.forward (send_free m n c q d w s hs)
      (Prefix.raw B e x (fun _ : Fin n => false) v w)).trans
    rw [send_read]
    exact test.1
  · apply (connect_taps A.inverse (read_free m n c q d w s hs)
      (Prefix.raw B e x y (clear s xs v) w)).trans
    rw [read_read,sides_clear _ _ _ _ _ (in_range hs).1]
    exact test.2

end Pair
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
