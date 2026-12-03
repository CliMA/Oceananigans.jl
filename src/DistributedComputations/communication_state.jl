using Adapt: Adapt

struct CommunicationState{E, M}
    pending_messages :: Threads.Atomic{UInt64}
    tag :: Base.RefValue{Union{Nothing, UInt64}} # `nothing` until the first halo exchange
    pack_event :: E
    mailbox :: M # to the progress worker, or `nothing`
end

# CommunicationState only lives on host, so never needs to be converted
Adapt.adapt_structure(to, cs::CommunicationState) = nothing
Architectures.on_architecture(arch, cs::CommunicationState) = cs

function communication_state(arch::Distributed)
    pack_event = new_event(arch)
    return CommunicationState(Threads.Atomic{UInt64}(0), Ref{Union{Nothing, UInt64}}(nothing), pack_event, progress_mailbox(pack_event))
end

function field_tag!(arch, state)
    if isnothing(state.tag[])
        field_count = Threads.atomic_add!(arch.field_count, UInt64(1))
        state.tag[] = UInt64(mod(field_count, MPI.tag_ub() ÷ halo_tag_slots))
    end
    return state.tag[]::UInt64
end

wait_for_messages!(_) = nothing
wait_for_messages!(f::Field) = wait_for_messages!(f.communication_buffers)

posted_by_main_thread(cs::CommunicationState) = CommunicationState(cs.pending_messages, cs.tag, cs.pack_event, nothing)
