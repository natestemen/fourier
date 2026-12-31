import Fourier.StaircaseActiveReserve

/-!
# A public counter at the entrance and exit of each secondary stage

A wire embedding specifies the layout of the counter in the common
register. Its gate charge holds for every layout. The order and local
words of all ordinary events are preserved.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open Budget CliffordT Primary Stream

variable {N p m b d u g n : ℕ}

abbrev LayoutAt (N p b m d u : ℕ) :=
  Fin (width N p ((N+1)^4) m u d (Exchange.slots b m) (steps b m) (digits N)) ↪
    Fin (room N p b m d u)

theorem exact_size : Nonempty (LayoutAt N p b m d u) :=
  ⟨(finCongr same).toEmbedding⟩

def tap (ρ : LayoutAt N p b m d u) :=
  CliffordT.place ρ (ctl N p ((N+1)^4) m u d (Exchange.slots b m) (steps b m) (digits N))

theorem tap_cost (big : M ≤ b) (wide : b ≤ m) (ρ : LayoutAt N p b m d u) :
    (tap ρ).length ≤ 4*M*b*(3004*(sizeBits N+p)^7) := by
  rw [tap,place_length,ctl]
  apply Counter.gates _ |>.trans
  have h : 1 ≤ b := (by decide : 1 ≤ M).trans big
  have hb : b ≤ 4*M*b := Nat.le_mul_of_pos_left b (by decide)
  have hd : digits N ≤ 2*(sizeBits N+p)^7 := by
    apply le_trans _ (Nat.mul_le_mul_left 2 (Nat.le_self_pow (by decide) _))
    unfold digits sizeBits
    omega
  have h0 := Nat.mul_le_mul_right (digits N) h
  have h1 := Nat.mul_le_mul_right (digits N) (bits_fit big wide)
  have h2 := Nat.mul_le_mul hb hd
  unfold bits at h1
  rw [Nat.mul_left_comm (4*M*b) 2] at h2
  rw [Nat.mul_left_comm (4*M*b) 3004]
  simp only [Nat.mul_assoc,Nat.one_mul] at h0 h1 h2 ⊢
  omega

def charge (C : Circuit n) (S : Stage n) : Stage n :=
  { S with first := C ++ S.first, last := S.last ++ C }

theorem program (C : Circuit n) (S : Stage n) (cut : Job → Circuit n) :
    (charge C S).program cut = C ++ S.program cut ++ C := by
  simp only [Stage.program,Stage.body,charge,List.append_assoc]

theorem increase (S : Stage n) (h : S.Cells b m (g*(sizeBits N+p)^7)) :
    S.Cells b m ((g+3004)*(sizeBits N+p)^7) := by
  have le := Nat.mul_le_mul_right ((sizeBits N+p)^7) (Nat.le_add_right g 3004)
  exact ⟨h.first.trans (Nat.mul_le_mul_left _ le),
    fun i hi => (h.slot i hi).trans (Nat.mul_le_mul_left _ le),
    h.last.trans (Nat.mul_le_mul_left _ le)⟩

theorem charged (big : M ≤ b) (wide : b ≤ m) (ρ : LayoutAt N p b m d u)
    (S : Stage (room N p b m d u)) (h : S.Cells b m (g*(sizeBits N+p)^7)) :
    (charge (tap ρ) S).Cells b m ((g+3004)*(sizeBits N+p)^7) := by
  refine ⟨?_,(increase S h).slot,?_⟩
  · simp only [charge,List.length_append]
    exact (Nat.add_le_add (tap_cost big wide ρ) h.first).trans_eq (by ring)
  · simp only [charge,List.length_append]
    exact (Nat.add_le_add h.last (tap_cost big wide ρ)).trans_eq (by ring)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
